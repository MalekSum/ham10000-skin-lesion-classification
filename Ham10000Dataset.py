from torch.utils.data import Dataset
from os.path import join
from PIL import Image
from torchvision import transforms
from prepare_data import get_data

ALL_CLASSES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']

basic_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])


class HAM10000Dataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df
        self.transform = transform
        self.label_map = {category: idx for idx, category in enumerate(sorted(ALL_CLASSES))}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = self.df.iloc[idx]['image_path']
        img = Image.open(img_path)

        if self.transform:
            img = self.transform(img)

        label_str = self.df.iloc[idx]['dx']
        label = self.label_map[label_str]

        return img, label


if __name__ == "__main__":
    train, _, _ = get_data(
        'data/HAM10000_metadata.csv',
        ['data/HAM10000_images_part_1',
         'data/HAM10000_images_part_2'])
    dataset = HAM10000Dataset(train, transform=basic_transform)
    print("dataset len: ", len(dataset))

    img, label = dataset[0]
    print("Label:", label)