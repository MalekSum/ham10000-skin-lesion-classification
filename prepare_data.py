import pandas as pd
from os import listdir
from os.path import join, isfile
from sklearn.model_selection import train_test_split

def load_clean_data(path):
    df = pd.read_csv(path)
    print(df.isna().sum())
    return df

def build_image_path_map(paths):
    file_org = []
    file_path = []

    for path1 in paths:
        onlyfiles1 = [f for f in listdir(path1) if isfile(join(path1, f))]

        file_path1 = []
        file_org1 = []

        for file1 in onlyfiles1:
            file_path1.append(join(path1, file1))
            file_org1.append(file1.replace('.jpg', ''))

        file_org += file_org1
        file_path += file_path1

    dic = dict(zip(file_org, file_path))
    return dic

def load_build(df, dic):
    df['image_path'] = df['image_id'].map(dic)
    missing = df['image_path'].isna().sum()
    print('there is missing images :', missing)
    return df

def split_data(df, rand_state=42):
    xy_lesion_dx = df[['lesion_id', 'dx']].groupby(df['lesion_id']).first()

    x = xy_lesion_dx.index
    x = x.to_numpy()
    y = xy_lesion_dx['dx'].to_numpy()

    x_train_lesion, x_temp_lesion, _, y_temp_dx = train_test_split(
        x, y, test_size=0.3, random_state=rand_state, stratify=y)
    x_val_lesion, x_test_lesion, _, _ = train_test_split(
        x_temp_lesion, y_temp_dx, test_size=0.5, random_state=rand_state, stratify=y_temp_dx)

    train_bool = df['lesion_id'].isin(x_train_lesion)
    train_df = df[['lesion_id', 'image_id', 'image_path', 'dx']][train_bool]

    val_bool = df['lesion_id'].isin(x_val_lesion)
    val_df = df[['lesion_id', 'image_id', 'image_path', 'dx']][val_bool]

    test_bool = df['lesion_id'].isin(x_test_lesion)
    test_df = df[['lesion_id', 'image_id', 'image_path', 'dx']][test_bool]

    assert len(set(train_df['image_id']) & set(val_df['image_id'])) == 0, "Leakage between train and val!"
    assert len(set(train_df['image_id']) & set(test_df['image_id'])) == 0, "Leakage between train and test!"
    assert len(set(val_df['image_id']) & set(test_df['image_id'])) == 0, "Leakage between val and test!"

    return train_df, val_df, test_df

def get_data(path, paths):
    df = load_clean_data(path)
    dic = build_image_path_map(paths)
    new_df = load_build(df, dic)
    train, val, test = split_data(new_df)
    return train, val, test


if __name__ == "__main__":
    path1 = 'data/HAM10000_images_part_1'
    path2 = 'data/HAM10000_images_part_2'

    train, val, test = get_data(
        'data/HAM10000_metadata.csv', [path1, path2])
    print(len(train) + len(val) + len(test))