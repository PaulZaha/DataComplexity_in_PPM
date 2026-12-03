import tensorflow as tf
from tensorflow.keras import layers


def get_next_activity_model(max_case_length, vocab_size, output_dim, model_name):
    recurrent_layers = {
        "lstm": layers.LSTM,
        "rnn": layers.SimpleRNN,
    }
    if model_name not in recurrent_layers:
        raise ValueError(f"Unknown recurrent model: {model_name}")

    inputs = layers.Input(shape=(max_case_length,), dtype="int32")
    x = layers.Embedding(vocab_size, 36, mask_zero=True)(inputs)
    x = recurrent_layers[model_name](64)(x)
    x = layers.Dense(64, activation="relu", kernel_initializer="he_normal")(x)
    outputs = layers.Dense(output_dim, activation="linear")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name=f"next_activity_{model_name}")
