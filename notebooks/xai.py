import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import cv2
from PIL import Image
from torchvision import transforms
sys.path.append('..')

from dataset import ChestXrayDataset, val_transform
from train import build_model

# ---- Config ----
CLASSES  = ['NORMAL', 'PNEUMONIA']
DEVICE   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
IMG_SIZE = 224

# ---- Load model ----
def load_model(arch):
    model = build_model(arch)
    model.load_state_dict(
        torch.load(f'models/{arch}_best.pth', map_location=DEVICE))
    model.eval().to(DEVICE)
    return model


# ---- Preprocess image ----
def preprocess(img_path):
    pil_img  = Image.open(img_path).convert('RGB')
    rgb_np   = np.array(pil_img.resize((IMG_SIZE, IMG_SIZE))) / 255.0
    tensor   = val_transform(pil_img).unsqueeze(0).to(DEVICE)
    return pil_img, rgb_np.astype(np.float32), tensor


# ---- Grad-CAM ----
def run_gradcam(model, arch, tensor, rgb_np):
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image

    if arch == 'resnet101':
        target_layers = [model.layer4[-1]]
    elif arch == 'densenet121':
        target_layers = [model.features.denseblock4.denselayer16.conv2]
    elif arch == 'efficientnet_b0':
        target_layers = [model.features[-1]]
    elif arch == 'vgg16':
        target_layers = [model.features[-1]]

    cam           = GradCAM(model=model, target_layers=target_layers)
    grayscale_cam = cam(input_tensor=tensor)[0]
    visualization = show_cam_on_image(rgb_np, grayscale_cam, use_rgb=True)
    return visualization


# ---- LIME ----
def run_lime(model, rgb_np):
    from lime import lime_image
    from skimage.segmentation import mark_boundaries

    def predict_fn(images):
        imgs = torch.tensor(
            images.transpose(0, 3, 1, 2), dtype=torch.float32).to(DEVICE)
        with torch.no_grad():
            out = torch.softmax(model(imgs), dim=1).cpu().numpy()
        return out

    explainer   = lime_image.LimeImageExplainer()
    image_uint8 = (rgb_np * 255).astype(np.uint8)
    explanation = explainer.explain_instance(
        image_uint8, predict_fn, top_labels=2, num_samples=300)

    temp, mask = explanation.get_image_and_mask(
        explanation.top_labels[0],
        positive_only=True, num_features=8, hide_rest=False)
    lime_img = mark_boundaries(temp / 255.0, mask)
    return lime_img


# ---- SHAP ----
# ---- SHAP ----
# ---- SHAP ----
def run_shap(model, tensor, rgb_np):
    import shap

    background    = tensor.repeat(5, 1, 1, 1)
    tensor_clone  = tensor.clone().detach().requires_grad_(True)

    explainer = shap.GradientExplainer(model, background)
    shap_vals = explainer.shap_values(tensor_clone)

    # shap_vals is a list of arrays, one per class
    # Take first class, first image → shape (3, 224, 224)
    shap_arr = np.abs(shap_vals[0][0])  # shape (3, 224, 224)

    # Mean across channels → shape (224, 224)
    shap_map = shap_arr.mean(axis=0)
    shap_map = (shap_map - shap_map.min()) / (shap_map.max() - shap_map.min() + 1e-8)

    # Resize to match rgb_np just in case
    shap_map = cv2.resize(shap_map, (224, 224))

    # Overlay heatmap on original image
    heatmap = cv2.applyColorMap(
        (shap_map * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB) / 255.0  # shape (224,224,3)

    overlay = 0.5 * rgb_np + 0.5 * heatmap
    return np.clip(overlay, 0, 1)

# ---- Generate Panel ----
def generate_panel(arch, img_path, save_dir='xai_outputs'):
    print(f"\nGenerating XAI panel: {arch} | {os.path.basename(img_path)}")

    pil_img, rgb_np, tensor = preprocess(img_path)
    model = load_model(arch)

    # Get prediction
    with torch.no_grad():
        probs     = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
    pred_idx   = int(np.argmax(probs))
    pred_label = CLASSES[pred_idx]
    confidence = probs[pred_idx]

    print(f"  Prediction: {pred_label} ({confidence:.1%})")
    print(f"  Running Grad-CAM...")
    gradcam_img = run_gradcam(model, arch, tensor, rgb_np)

    print(f"  Running LIME...")
    lime_img = run_lime(model, rgb_np)

    print(f"  Running SHAP...")
    shap_img = run_shap(model, tensor, rgb_np)

    # Save panel
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    axes[0].imshow(rgb_np);      axes[0].set_title('Original X-Ray',  fontsize=13)
    axes[1].imshow(gradcam_img); axes[1].set_title('Grad-CAM',        fontsize=13)
    axes[2].imshow(lime_img);    axes[2].set_title('LIME',            fontsize=13)
    axes[3].imshow(shap_img);    axes[3].set_title('SHAP',            fontsize=13)

    for ax in axes:
        ax.axis('off')

    fig.suptitle(
        f'{arch} | Prediction: {pred_label} ({confidence:.1%})',
        fontsize=15, fontweight='bold')
    plt.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(
        save_dir, f'{arch}_{pred_label}_{os.path.basename(img_path)}')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Panel saved: {save_path}")
    return save_path


# ---- Main ----
if __name__ == '__main__':
    # Pick one test image from each class
    normal_img   = 'data/chest_xray/test/NORMAL/IM-0001-0001.jpeg'
    pneumonia_img = 'data/chest_xray/test/PNEUMONIA/person1_bacteria_1.jpeg'

    # Verify images exist
    for path in [normal_img, pneumonia_img]:
        if not os.path.exists(path):
            print(f"Finding image at: {path}")
            folder = os.path.dirname(path)
            first  = os.listdir(folder)[0]
            path   = os.path.join(folder, first)
            print(f"Using: {path}")

    # Get actual first images from test folders
    normal_img    = os.path.join(
        'data/chest_xray/test/NORMAL',
        os.listdir('data/chest_xray/test/NORMAL')[0])
    pneumonia_img = os.path.join(
        'data/chest_xray/test/PNEUMONIA',
        os.listdir('data/chest_xray/test/PNEUMONIA')[0])

    print(f"Test images:")
    print(f"  Normal:    {normal_img}")
    print(f"  Pneumonia: {pneumonia_img}")

    # Generate panels for all 4 models x 2 images = 8 panels
    for arch in ['efficientnet_b0', 'densenet121', 'resnet101', 'vgg16']:
        for img_path in [normal_img, pneumonia_img]:
            generate_panel(arch, img_path)

    print("\n🎉 All XAI panels generated in xai_outputs/ folder!")