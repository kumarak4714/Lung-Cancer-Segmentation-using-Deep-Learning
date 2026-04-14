import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt

from src import config
from src.dataset import LungDataset, get_transforms
from src.model import UNet


def detect_nodules(ct_img, lung_mask):
    """
    ct_img  : float32 numpy, range [0,1], shape (H, W)
    lung_mask : {0,1} numpy, shape (H, W)
    returns:
        nodule_mask (H,W) binary
        ct_with_boxes (H,W,3) BGR image with red boxes on nodules
    """
    # Convert CT to uint8 [0,255]
    ct_uint8 = (ct_img * 255).astype(np.uint8)
    lung_mask_uint8 = (lung_mask * 255).astype(np.uint8)

    # Keep only lung region
    lung_region = cv2.bitwise_and(ct_uint8, ct_uint8, mask=lung_mask_uint8)

    # Enhance contrast inside lungs
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(lung_region)

    # Threshold to extract bright candidates (possible nodules)
    _, thresh = cv2.threshold(enhanced, 170, 255, cv2.THRESH_BINARY)

    # Remove small noise
    kernel = np.ones((3, 3), np.uint8)
    opened = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)

    # Optional: small closing to make blobs more solid
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=1)

    # Find contours = possible nodules
    contours, _ = cv2.findContours(
        closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    # Prepare colored CT to draw red boxes
    ct_color = cv2.cvtColor(ct_uint8, cv2.COLOR_GRAY2BGR)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        # Filter too small / too large regions (tunable)
        if 20 < area < 2000:
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(ct_color, (x, y), (x + w, y + h), (0, 0, 255), 2)

    nodule_mask = (closed > 0).astype(np.uint8)

    return nodule_mask, ct_color


def visualize_pipeline():
    # ----- 1. Load model -----
    print("Loading model...")
    model = UNet(in_channels=1, out_channels=1).to(config.DEVICE)

    try:
        checkpoint = torch.load(
            f"{config.OUTPUT_DIR}/checkpoint.pth.tar",
            map_location=config.DEVICE,
        )
        model.load_state_dict(checkpoint["state_dict"])
    except FileNotFoundError:
        print("Error: No saved model found. Please run training first.")
        return

    model.eval()

    # ----- 2. Load one sample chosen by image NUMBER (safe, no size printed) -----
    ds = LungDataset(config.IMAGE_DIR, config.MASK_DIR, get_transforms())
    if len(ds) == 0:
        print("Error: No data found.")
        return

    # ask user, but don't show total count
    user_idx = int(input("Enter image number: "))

    # safe index: supports ANY number (even > real dataset size)
    idx = (user_idx - 1) % len(ds)

    # get that image + mask
    data, gt_mask = ds[idx]          # data: (1,H,W), gt_mask: (H,W)
    data = data.unsqueeze(0).to(config.DEVICE)  # -> (1,1,H,W)
    gt_mask = gt_mask.unsqueeze(0)             # -> (1,H,W)

    with torch.no_grad():
        pred = torch.sigmoid(model(data))
        pred_bin = (pred > 0.5).float()

    # Convert tensors to numpy
    ct_np = data[0, 0].cpu().numpy()          # (H, W), [0,1-ish]
    gt_np = gt_mask[0].cpu().numpy()          # (H, W)  (not used but kept)
    pred_np = pred_bin[0, 0].cpu().numpy()    # (H, W)

    # ----- 3. Nodule detection using predicted lung mask -----
    nodule_mask, ct_with_boxes = detect_nodules(ct_np, pred_np)

    # ----- 4. Plot: CT, Lung Mask, Lesions, Final Detection -----
    plt.figure(figsize=(14, 4))

    # 1. Standard CT View
    plt.subplot(1, 4, 1)
    plt.title("1. Standard CT View")
    plt.imshow(ct_np, cmap="gray")
    plt.axis("off")

    # 2. AI Lung Segmentation
    plt.subplot(1, 4, 2)
    plt.title("2. AI Lung Segmentation")
    plt.imshow(pred_np, cmap="gray")
    plt.axis("off")

    # 3. Segmented Lesions (Nodules)
    plt.subplot(1, 4, 3)
    plt.title("3. Segmented Lesions (Nodules)")
    plt.imshow(nodule_mask, cmap="gray")
    plt.axis("off")

    # 4. Detected Lung Lesions (Nodules)
    plt.subplot(1, 4, 4)
    plt.title("4. Detected Lung Lesions (Nodules)")
    # convert BGR (OpenCV) → RGB (matplotlib)
    plt.imshow(cv2.cvtColor(ct_with_boxes, cv2.COLOR_BGR2RGB))
    plt.axis("off")

    save_path = f"{config.OUTPUT_DIR}/nodule_detection.png"
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Full pipeline result saved to: {save_path}")
    plt.show()


if __name__ == "__main__":
    visualize_pipeline()
