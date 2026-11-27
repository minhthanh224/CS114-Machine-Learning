from src.dataset import get_dataloaders

if __name__ == "__main__":
    data = get_dataloaders(batch_size=32, img_size=224, num_workers=0)
    