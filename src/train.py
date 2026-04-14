import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from src.dataset import LungDataset, get_transforms
from src.model import UNet
from src import config


class DiceLoss(torch.nn.Module):
    def forward(self, pred, target, smooth=1):
        pred = torch.sigmoid(pred).view(-1)
        target = target.view(-1)
        inter = (pred * target).sum()
        return 1 - (2 * inter + smooth) / (pred.sum() + target.sum() + smooth)


def train_one_epoch(loader, model, opt, loss_fn):
    loop = tqdm(loader)
    for data, mask in loop:
        data = data.to(config.DEVICE)
        mask = mask.float().unsqueeze(1).to(config.DEVICE)  # B×1×H×W

        # Forward
        pred = model(data)
        loss = loss_fn(pred, mask)

        # Backward
        opt.zero_grad()
        loss.backward()
        opt.step()

        loop.set_postfix(loss=loss.item())


if __name__ == "__main__":
    print("Using:", config.DEVICE)
    model = UNet(in_channels=1, out_channels=1).to(config.DEVICE)
    opt = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    loss_fn = DiceLoss()

    ds = LungDataset(config.IMAGE_DIR, config.MASK_DIR, get_transforms())
    if len(ds) == 0:
        raise SystemExit("❌ No images found in data/images & data/masks")

    loader = DataLoader(ds, batch_size=config.BATCH_SIZE, shuffle=True)

    for e in range(config.NUM_EPOCHS):
        print(f"Epoch {e+1}/{config.NUM_EPOCHS}")
        train_one_epoch(loader, model, opt, loss_fn)
        torch.save(
            {"state_dict": model.state_dict()},
            f"{config.OUTPUT_DIR}/checkpoint.pth.tar",
        )
