import tensorflow as tf
import numpy as np
from collections import namedtuple
import drawing

MAX_CHAR_LEN = getattr(drawing, 'MAX_CHAR_LEN', 75)


LSTMAttentionCellState = namedtuple(
    'LSTMAttentionCellState',

    ['c1', 'h1', 'c2', 'h2', 'c3', 'h3', 'alpha', 'beta', 'kappa', 'w', 'phi']
)

class LSTMAttentionCell(tf.keras.layers.Layer):

    def __init__(
        self,
        lstm_size,
        num_attn_mixture_components,
        attention_values_dim,
        num_output_mixture_components,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.lstm_size = lstm_size
        self.num_attn_mixture_components = num_attn_mixture_components
        self.attention_values_dim = attention_values_dim
        self.num_output_mixture_components = num_output_mixture_components
        self.input_stroke_dim = 3


        self.lstm_cell1 = tf.keras.layers.LSTMCell(self.lstm_size, name="lstm_cell_1")
        self.lstm_cell2 = tf.keras.layers.LSTMCell(self.lstm_size, name="lstm_cell_2")
        self.lstm_cell3 = tf.keras.layers.LSTMCell(self.lstm_size, name="lstm_cell_3")
        self.attention_dense = tf.keras.layers.Dense(3 * self.num_attn_mixture_components, name='attention_dense')

        self._state_size = LSTMAttentionCellState(
            c1=self.lstm_size, h1=self.lstm_size,
            c2=self.lstm_size, h2=self.lstm_size,
            c3=self.lstm_size, h3=self.lstm_size,
            alpha=self.num_attn_mixture_components,
            beta=self.num_attn_mixture_components,
            kappa=self.num_attn_mixture_components,
            w=self.attention_values_dim,
            phi=MAX_CHAR_LEN
        )
        self._output_size = self.lstm_size


    def build(self, input_shape):
        batch_size, input_dim = input_shape
        lstm1_input_dim = self.attention_values_dim + input_dim
        self.lstm_cell1.build(tf.TensorShape([None, lstm1_input_dim]))
        lstm2_input_dim = input_dim + self.lstm_size + self.attention_values_dim
        self.lstm_cell2.build(tf.TensorShape([None, lstm2_input_dim]))
        lstm3_input_dim = input_dim + self.lstm_size + self.attention_values_dim
        self.lstm_cell3.build(tf.TensorShape([None, lstm3_input_dim]))
        attn_dense_input_dim = self.attention_values_dim + input_dim + self.lstm_size
        self.attention_dense.build(tf.TensorShape([None, attn_dense_input_dim]))
        self.built = True

    @property
    def state_size(self):
        return LSTMAttentionCellState(
            c1=self.lstm_size, h1=self.lstm_size,
            c2=self.lstm_size, h2=self.lstm_size,
            c3=self.lstm_size, h3=self.lstm_size,
            alpha=self.num_attn_mixture_components,
            beta=self.num_attn_mixture_components,
            kappa=self.num_attn_mixture_components,
            w=self.attention_values_dim,
            phi=MAX_CHAR_LEN
        )

    @property
    def output_size(self):
       return self._output_size

    def get_initial_state(self, inputs=None, batch_size=None, dtype=None):
        if batch_size is None:
             if inputs is not None: batch_size = tf.shape(inputs)[0]
             else: raise ValueError("Need batch_size or inputs.")
        if dtype is None: dtype = tf.float32
        return LSTMAttentionCellState(
            c1=tf.zeros([batch_size, self.lstm_size], dtype=dtype), h1=tf.zeros([batch_size, self.lstm_size], dtype=dtype),
            c2=tf.zeros([batch_size, self.lstm_size], dtype=dtype), h2=tf.zeros([batch_size, self.lstm_size], dtype=dtype),
            c3=tf.zeros([batch_size, self.lstm_size], dtype=dtype), h3=tf.zeros([batch_size, self.lstm_size], dtype=dtype),
            alpha=tf.zeros([batch_size, self.num_attn_mixture_components], dtype=dtype),
            beta=tf.zeros([batch_size, self.num_attn_mixture_components], dtype=dtype),
            kappa=tf.zeros([batch_size, self.num_attn_mixture_components], dtype=dtype),
            w=tf.zeros([batch_size, self.attention_values_dim], dtype=dtype),
            phi=tf.zeros([batch_size, MAX_CHAR_LEN], dtype=dtype)
        )


    def call(self, inputs, states, constants=None, training=None):
        if constants is None: raise ValueError("Constants required.")
        attention_values, attention_values_lengths = constants


        prev_state = states[0]
        batch_size = tf.shape(inputs)[0]

        actual_char_len = tf.shape(attention_values)[1]



        char_seq_len_mask_dynamic = tf.sequence_mask(attention_values_lengths, maxlen=actual_char_len, dtype=tf.float32)



        s1_in = tf.concat([prev_state.w, inputs], axis=1)
        s1_out, (h1, c1) = self.lstm_cell1(s1_in, states=[prev_state.h1, prev_state.c1], training=training)


        attention_fc_inputs = tf.concat([prev_state.w, inputs, s1_out], axis=1)
        attention_params = self.attention_dense(attention_fc_inputs)
        alpha_p, beta_p, kappa_p = tf.split(tf.nn.softplus(attention_params), 3, axis=1)
        kappa = prev_state.kappa + kappa_p / 25.0
        beta = tf.clip_by_value(beta_p, 1e-2, np.inf)
        alpha = alpha_p


        u = tf.cast(tf.range(actual_char_len), dtype=tf.float32)
        u_expanded = tf.reshape(u, [1, 1, actual_char_len])

        kappa_expanded = tf.expand_dims(kappa, axis=2)
        alpha_expanded = tf.expand_dims(alpha, axis=2)
        beta_expanded = tf.expand_dims(beta, axis=2)


        phi_components = alpha_expanded * tf.exp(-tf.square(kappa_expanded - u_expanded) / beta_expanded)


        phi_flat = tf.reduce_sum(phi_components, axis=1)


        phi_masked = phi_flat * char_seq_len_mask_dynamic


        phi_expanded_w = tf.expand_dims(phi_masked, axis=2)

        w = tf.reduce_sum(phi_expanded_w * attention_values, axis=1)


        s2_in = tf.concat([inputs, s1_out, w], axis=1)
        s2_out, (h2, c2) = self.lstm_cell2(s2_in, states=[prev_state.h2, prev_state.c2], training=training)
        s3_in = tf.concat([inputs, s2_out, w], axis=1)
        s3_out, (h3, c3) = self.lstm_cell3(s3_in, states=[prev_state.h3, prev_state.c3], training=training)



        phi_padded = tf.pad(
            phi_masked,

            [[0, 0], [0, MAX_CHAR_LEN - actual_char_len]],
            constant_values=0.0
        )

        phi_padded = tf.ensure_shape(phi_padded, [None, MAX_CHAR_LEN])


        new_state = LSTMAttentionCellState(
            c1=c1, h1=h1, c2=c2, h2=h2, c3=c3, h3=h3, alpha=alpha,
            beta=beta, kappa=kappa, w=w, phi=phi_padded
        )

        return s3_out, [new_state]