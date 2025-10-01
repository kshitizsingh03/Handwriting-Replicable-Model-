import tensorflow as tf
import numpy as np
import os
import drawing


MAX_STROKE_LEN = getattr(drawing, 'MAX_STROKE_LEN', 1200)
MAX_CHAR_LEN = getattr(drawing, 'MAX_CHAR_LEN', 75)


def load_preprocessed_data(data_dir="data/processed"):

    print(f"Loading data from {data_dir}...")
    try:
        data_cols = ['x', 'x_len', 'c', 'c_len']
        data = [np.load(os.path.join(data_dir, f'{i}.npy'), allow_pickle=True) for i in data_cols]
        print(f"Data loaded successfully. Shapes:")
        for name, arr in zip(data_cols, data):
            print(f"  {name}: {arr.shape}")

        data[0] = data[0].astype(np.float32)
        data[1] = data[1].astype(np.int32)
        data[2] = data[2].astype(np.int32)
        data[3] = data[3].astype(np.int32)
        return dict(zip(data_cols, data))
    except FileNotFoundError as e:
        print(f"Error loading data: {e}")
        print("Please ensure 'prepare_data.py' (or equivalent) has run and the .npy files exist.")
        raise

def preprocess_batch(x, x_len, c, c_len):

    input_len = x_len - 1



    input_len = tf.maximum(input_len, 0)
    x_input = x[:input_len, :]


    y_target = x[1:x_len, :]





    c_input = c


    return (x_input, input_len, c_input, c_len), y_target


def create_tf_dataset(data_dict, batch_size, shuffle=True, buffer_size=10000, is_training=True):

    dataset = tf.data.Dataset.from_tensor_slices((
        data_dict['x'], data_dict['x_len'], data_dict['c'], data_dict['c_len']
    ))

    if shuffle:
        dataset = dataset.shuffle(buffer_size)


    dataset = dataset.map(preprocess_batch, num_parallel_calls=tf.data.AUTOTUNE)





    dataset = dataset.padded_batch(
        batch_size,
        padded_shapes=(
            ([MAX_STROKE_LEN -1 , 3],
             [],
             [MAX_CHAR_LEN],
             []),
            [MAX_STROKE_LEN -1, 3]
        ),
        padding_values=(
            (0.0,
             0,
             0,
             0),
            0.0
        ),
        drop_remainder=is_training
    )

    dataset = dataset.prefetch(tf.data.experimental.AUTOTUNE)

    print(f"Dataset created with batch size {batch_size}. Drop remainder: {is_training}")
    return dataset


def get_datasets(data_dir, batch_size, val_batch_size, train_split=0.95, random_state=2018):
    data_dict = load_preprocessed_data(data_dir)
    num_samples = data_dict['x'].shape[0]


    indices = np.arange(num_samples)
    np.random.seed(random_state)
    np.random.shuffle(indices)

    num_train = int(train_split * num_samples)
    train_indices = indices[:num_train]
    val_indices = indices[num_train:]

    train_data = {key: data_dict[key][train_indices] for key in data_dict}
    val_data = {key: data_dict[key][val_indices] for key in data_dict}

    print(f'Train size {len(train_indices)}')
    print(f'Val size {len(val_indices)}')

    train_dataset = create_tf_dataset(train_data, batch_size, shuffle=True, is_training=True)
    val_dataset = create_tf_dataset(val_data, val_batch_size, shuffle=False, is_training=False)

    return train_dataset, val_dataset