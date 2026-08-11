
import tensorflow as tf
from tensorflow.keras import layers


class TransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1):
        super(TransformerBlock, self).__init__()
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = tf.keras.Sequential(
            [layers.Dense(ff_dim, activation="relu"), layers.Dense(embed_dim),]
        )
        self.layernorm_a = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm_b = layers.LayerNormalization(epsilon=1e-6)
        self.dropout_a = layers.Dropout(rate)
        self.dropout_b = layers.Dropout(rate)

    def call(self, inputs, training=True, mask=None):
        attention_mask = None
        if mask is not None:
            # [batch, seq] -> [batch, 1, seq] to mask attention over pads.
            attention_mask = tf.cast(mask[:, tf.newaxis, :], tf.int32)

        attn_output = self.att(inputs, inputs, attention_mask=attention_mask)
        attn_output = self.dropout_a(attn_output, training=training)
        out_a = self.layernorm_a(inputs + attn_output)
        ffn_output = self.ffn(out_a)
        ffn_output = self.dropout_b(ffn_output, training=training)
        return self.layernorm_b(out_a + ffn_output)


class TokenAndPositionEmbedding(layers.Layer):
    def __init__(self, maxlen, vocab_size, embed_dim):
        super(TokenAndPositionEmbedding, self).__init__()
        self.token_emb = layers.Embedding(
            input_dim=vocab_size,
            output_dim=embed_dim,
            mask_zero=True,
        )
        self.pos_emb = layers.Embedding(input_dim=maxlen, output_dim=embed_dim)

    def call(self, x):
        maxlen = tf.shape(x)[-1]
        positions = tf.range(start=0, limit=maxlen, delta=1)
        positions = self.pos_emb(positions)
        x = self.token_emb(x)
        return x + positions


class MaskedAveragePooling1D(layers.Layer):
    def call(self, inputs, mask):
        mask = tf.cast(mask, inputs.dtype)
        mask = tf.expand_dims(mask, axis=-1)
        masked_inputs = inputs * mask
        summed = tf.reduce_sum(masked_inputs, axis=1)
        counts = tf.reduce_sum(mask, axis=1)
        return tf.math.divide_no_nan(summed, counts)

def get_next_activity_model(max_case_length, vocab_size, output_dim, 
    embed_dim = 36, num_heads = 4, ff_dim = 64,
    dropout_rate = 0.5):
    inputs = layers.Input(shape=(max_case_length,), dtype="int32")
    token_mask = layers.Lambda(
        lambda t: tf.not_equal(t, 0),
        name="token_mask",
    )(inputs)
    x = TokenAndPositionEmbedding(max_case_length, vocab_size, embed_dim)(inputs)
    x = TransformerBlock(embed_dim, num_heads, ff_dim, rate=dropout_rate)(
        x, mask=token_mask
    )
    x = MaskedAveragePooling1D()(x, mask=token_mask)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(64, activation="relu", kernel_initializer='he_normal')(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(output_dim, activation="linear")(x)
    transformer = tf.keras.Model(inputs=inputs, outputs=outputs,
        name = "next_activity_transformer")
    return transformer

def get_next_time_model(max_case_length, vocab_size, output_dim = 1, 
    embed_dim = 36, num_heads = 4, ff_dim = 64, dropout_rate = 0.1):

    inputs = layers.Input(shape=(max_case_length,), dtype="int32")
    # Three time-based features
    time_inputs = layers.Input(shape=(3,)) 
    x = TokenAndPositionEmbedding(max_case_length, vocab_size, embed_dim)(inputs)
    x = TransformerBlock(embed_dim, num_heads, ff_dim, rate=dropout_rate)(x)
    x = layers.GlobalAveragePooling1D()(x)
    x_t = layers.Dense(32, activation="relu", kernel_initializer='he_normal')(time_inputs)
    x = layers.Concatenate()([x, x_t])
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(128, activation="relu", kernel_initializer='he_normal')(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(output_dim, activation="linear")(x)
    transformer = tf.keras.Model(inputs=[inputs, time_inputs], outputs=outputs,
        name = "next_time_transformer")
    return transformer

def get_remaining_time_model(max_case_length, vocab_size, output_dim = 1, 
    embed_dim = 36, num_heads = 4, ff_dim = 64, dropout_rate = 0.1):

    inputs = layers.Input(shape=(max_case_length,), dtype="int32")
    # Three time-based features
    time_inputs = layers.Input(shape=(3,)) 
    x = TokenAndPositionEmbedding(max_case_length, vocab_size, embed_dim)(inputs)
    x = TransformerBlock(embed_dim, num_heads, ff_dim, rate=dropout_rate)(x)
    x = layers.GlobalAveragePooling1D()(x)
    x_t = layers.Dense(32, activation="relu", kernel_initializer='he_normal')(time_inputs)
    x = layers.Concatenate()([x, x_t])
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(128, activation="relu", kernel_initializer='he_normal')(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(output_dim, activation="linear")(x)
    transformer = tf.keras.Model(inputs=[inputs, time_inputs], outputs=outputs,
        name = "remaining_time_transformer")
    return transformer