from prepare_data import get_data
from Ham10000Dataset import HAM10000Dataset, basic_transform
from torch.utils.data import DataLoader

def data_loading(path, paths):
    train, val, test = get_data(path, paths)

    train_data = HAM10000Dataset(train, transform=basic_transform)
    val_data   = HAM10000Dataset(val, transform=basic_transform)
    test_data  = HAM10000Dataset(test, transform=basic_transform)

    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    val_loader   = DataLoader(val_data, batch_size=32, shuffle=False)
    test_loader  = DataLoader(test_data, batch_size=32, shuffle=False)

    images, labels = next(iter(train_loader))
    print('batch images shape : ', images.shape)
    print('batch labels shape : ', labels.shape)
    print('labels : ', labels)

    return train_loader, val_loader, test_loader


if __name__ == '__main__':
    train_loader, val_loader, test_loader = data_loading(
        'data/HAM10000_metadata.csv',
        ['data/HAM10000_images_part_1',
         'data/HAM10000_images_part_2'])