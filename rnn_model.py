import tensorflow as tf
import numpy as np
import drawing
from rnn_cell import LSTMAttentionCell, LSTMAttentionCellState


MAX_CHAR_LEN = getattr(drawing, 'MAX_CHAR_LEN', 75)
MAX_STROKE_LEN = getattr(drawing, 'MAX_STROKE_LEN', 1200)


class RNNModel(tf.keras.Model):
    def __init__(self, lstm_size, num_attn_mixture_components,
                 attention_values_dim, num_output_mixture_components,
                 **kwargs):
        super().__init__(**kwargs)
        self.lstm_size = lstm_size
        self.num_attn_mixture_components = num_attn_mixture_components
        self.attention_values_dim = attention_values_dim
        self.num_output_mixture_components = num_output_mixture_components
        self.output_units = num_output_mixture_components * 6 + 1


        self.attention_cell = LSTMAttentionCell(
            lstm_size=lstm_size,
            num_attn_mixture_components=num_attn_mixture_components,
            attention_values_dim=attention_values_dim,
            num_output_mixture_components=num_output_mixture_components
        )

        self.output_dense = tf.keras.layers.TimeDistributed(
            tf.keras.layers.Dense(self.output_units, name='gmm_output'),
            name='time_distributed_gmm'
        )

    def call(self, inputs, training=None, initial_state=None):
        """
        Forward pass for training with manual RNN loop.
        Inputs is expected to be a tuple/list:
        (x_input, x_len, c_input, c_len)
        """
        x_input, x_len, c_input, c_len = inputs
        batch_size = tf.shape(x_input)[0]

        padded_max_time = MAX_STROKE_LEN - 1

        max_time_dynamic = tf.shape(x_input)[1]



        c_input_safe = tf.clip_by_value(c_input, 0, self.attention_values_dim - 1)
        attention_values = tf.one_hot(c_input_safe, self.attention_values_dim, dtype=tf.float32)
        cell_constants = (attention_values, c_len)


        if initial_state is None:
            state_tuple = self.attention_cell.get_initial_state(batch_size=batch_size, dtype=tf.float32)
        else:
            state_tuple = initial_state


        outputs_ta = tf.TensorArray(
            dtype=tf.float32,
            size=padded_max_time,
            element_shape=tf.TensorShape([None, self.lstm_size]),
            clear_after_read=False,
            name='rnn_outputs_ta'
        )

        x_input_time_major = tf.transpose(x_input, [1, 0, 2])

        time_steps_mask = tf.sequence_mask(x_len, maxlen=max_time_dynamic, dtype=tf.bool)
        time_steps_mask_time_major = tf.transpose(time_steps_mask, [1, 0])

        time = tf.constant(0, dtype=tf.int32)

        def loop_body(t, current_state_tuple, outputs_ta_):

            x_t = tf.gather(x_input_time_major, t)
            cell_output_t, [next_state_tuple_raw] = self.attention_cell(
                x_t, [current_state_tuple], constants=cell_constants, training=training
            )
            current_mask_t = tf.gather(time_steps_mask_time_major, t)
            next_state_tuple = LSTMAttentionCellState._make(
                 tf.where(tf.expand_dims(current_mask_t, axis=-1), ns, cs) if ns.shape.rank > 1 else tf.where(current_mask_t, ns, cs)
                 for ns, cs in zip(next_state_tuple_raw, current_state_tuple)
            )
            outputs_ta_ = outputs_ta_.write(t, cell_output_t)
            return t + 1, next_state_tuple, outputs_ta_


        def loop_cond(t, *_):
            return t < max_time_dynamic


        _, final_state_tuple, outputs_ta = tf.while_loop(
            loop_cond,
            loop_body,
            loop_vars=[time, state_tuple, outputs_ta],

            maximum_iterations=padded_max_time
        )


        rnn_outputs_time_major = outputs_ta.stack()
        rnn_outputs = tf.transpose(rnn_outputs_time_major, [1, 0, 2])



        rnn_outputs = rnn_outputs[:, :max_time_dynamic, :]



        output_params = self.output_dense(rnn_outputs, training=training)
        return output_params, final_state_tuple


    @staticmethod
    def parse_parameters(z, num_output_mixture_components, eps=1e-8, sigma_eps=1e-4):

       param_splits = [
            num_output_mixture_components,
            2 * num_output_mixture_components,
            num_output_mixture_components,
            2 * num_output_mixture_components,
            1
       ]
       pis_raw, sigmas_log, rhos_atanh, mus_raw, es_logit = tf.split(
            z, param_splits, axis=-1
       )
       pis = tf.nn.softmax(pis_raw, axis=-1)
       sigmas = tf.clip_by_value(tf.exp(sigmas_log), sigma_eps, 1e8)
       rhos = tf.clip_by_value(tf.tanh(rhos_atanh), eps - 1.0, 1.0 - eps)
       mus = mus_raw
       es = tf.clip_by_value(tf.sigmoid(es_logit), eps, 1.0 - eps)
       return pis, mus, sigmas, rhos, es

    @staticmethod
    def nll_loss(y_true, y_pred_params, sequence_lengths, num_output_mixture_components, eps=1e-8):

        pis, mus, sigmas, rho, es = RNNModel.parse_parameters(
            y_pred_params, num_output_mixture_components, eps=eps
        )
        y_dx, y_dy, y_eos = tf.split(y_true, 3, axis=-1)
        mu_dx, mu_dy = tf.split(mus, 2, axis=-1)
        sigma_dx, sigma_dy = tf.split(sigmas, 2, axis=-1)
        Z_dx = tf.square((y_dx - mu_dx) / sigma_dx)
        Z_dy = tf.square((y_dy - mu_dy) / sigma_dy)
        Z_rho = 2 * rho * (y_dx - mu_dx) * (y_dy - mu_dy) / (sigma_dx * sigma_dy)
        Z = Z_dx + Z_dy - Z_rho
        one_minus_rho_sq = 1.0 - tf.square(rho)
        one_minus_rho_sq = tf.clip_by_value(one_minus_rho_sq, eps, 1e8)
        exp_term = -Z / (2.0 * one_minus_rho_sq)
        norm_const = 1.0 / (2.0 * np.pi * sigma_dx * sigma_dy * tf.sqrt(one_minus_rho_sq))
        gaussian_likelihoods_k = norm_const * tf.exp(exp_term)
        gmm_likelihood = tf.reduce_sum(pis * gaussian_likelihoods_k, axis=-1, keepdims=True)
        gmm_likelihood = tf.clip_by_value(gmm_likelihood, eps, 1e8)
        bernoulli_likelihood = tf.where(tf.equal(y_eos, 1.0), es, 1.0 - es)
        bernoulli_likelihood = tf.clip_by_value(bernoulli_likelihood, eps, 1.0 - eps)
        nll = -(tf.math.log(gmm_likelihood) + tf.math.log(bernoulli_likelihood))
        nll = tf.squeeze(nll, axis=-1)
        mask = tf.sequence_mask(sequence_lengths, maxlen=tf.shape(y_true)[1], dtype=tf.float32)
        masked_nll = nll * mask
        total_loss = tf.reduce_sum(masked_nll)
        total_valid_steps = tf.reduce_sum(mask)
        average_loss = total_loss / tf.maximum(total_valid_steps, 1.0)
        return average_loss

    @tf.function
    def sample(self, c_input, c_len, max_output_steps=1000, initial_input=None, initial_state_tuple=None, bias=0.0, temperature=1.0):

        batch_size = tf.shape(c_input)[0]
        alphabet_size = self.attention_values_dim
        num_components = self.num_output_mixture_components

        c_input_safe = tf.clip_by_value(c_input, 0, alphabet_size - 1)
        attention_values = tf.one_hot(c_input_safe, alphabet_size, dtype=tf.float32)
        cell_constants = (attention_values, c_len)

        if initial_state_tuple is None:
            current_state_tuple = self.attention_cell.get_initial_state(batch_size=batch_size, dtype=tf.float32)
        else:
            current_state_tuple = initial_state_tuple

        if initial_input is None:
            current_input = tf.tile(tf.constant([[0., 0., 1.]], dtype=tf.float32), [batch_size, 1])
        else:
             if tf.rank(initial_input) == 1: current_input = tf.expand_dims(initial_input, axis=0)
             else: current_input = initial_input
             if tf.shape(current_input)[0] == 1 and batch_size > 1: current_input = tf.tile(current_input, [batch_size, 1])

        outputs_ta = tf.TensorArray(
            dtype=tf.float32, size=max_output_steps, dynamic_size=False,
            element_shape=tf.TensorShape([None, 3]),
            clear_after_read=False, name="outputs_ta"
        )

        step = tf.constant(0, dtype=tf.int32)

        def cond(step, *_): return step < max_output_steps

        def body(step, current_input, current_state_tuple, outputs_ta):
             cell_output_t, [next_state_tuple] = self.attention_cell(
                 current_input, [current_state_tuple], constants=cell_constants, training=False
             )
             output_params = self.output_dense.layer(cell_output_t)

             pis_raw, sigmas_log, rhos_atanh, mus_raw, es_logit = tf.split(
                 output_params, [num_components, 2*num_components, num_components, 2*num_components, 1], axis=-1
             )
             pi_logits_biased = pis_raw
             pi_logits_temp_scaled = pi_logits_biased / tf.maximum(temperature, 1e-8)
             sampled_mixture_idx = tf.random.categorical(pi_logits_temp_scaled, 1, dtype=tf.int32)
             sampled_mixture_idx = tf.squeeze(sampled_mixture_idx, axis=-1)

             batch_indices = tf.range(tf.shape(output_params)[0], dtype=tf.int32)
             gather_indices = tf.stack([batch_indices, sampled_mixture_idx], axis=-1)

             mu_dx, mu_dy = tf.split(mus_raw, 2, axis=-1)
             sampled_mu_dx = tf.gather_nd(mu_dx, gather_indices)
             sampled_mu_dy = tf.gather_nd(mu_dy, gather_indices)

             sigma_log_dx, sigma_log_dy = tf.split(sigmas_log, 2, axis=-1)
             sampled_sigma_log_dx = tf.gather_nd(sigma_log_dx, gather_indices)
             sampled_sigma_log_dy = tf.gather_nd(sigma_log_dy, gather_indices)
             sampled_sigma_dx = tf.clip_by_value(tf.exp(sampled_sigma_log_dx), 1e-4, 1e8)
             sampled_sigma_dy = tf.clip_by_value(tf.exp(sampled_sigma_log_dy), 1e-4, 1e8)

             sampled_rho_atanh = tf.gather_nd(rhos_atanh, gather_indices)
             sampled_rho = tf.clip_by_value(tf.tanh(sampled_rho_atanh), -1.0 + 1e-8, 1.0 - 1e-8)

             z1 = tf.random.normal(tf.shape(sampled_mu_dx))
             z2 = tf.random.normal(tf.shape(sampled_mu_dx))
             sampled_dx = sampled_mu_dx + sampled_sigma_dx * z1
             sampled_dy = sampled_mu_dy + sampled_sigma_dy * (sampled_rho * z1 + tf.sqrt(1.0 - tf.square(sampled_rho)) * z2)

             es_prob = tf.sigmoid(es_logit)
             sampled_eos = tf.cast(tf.random.uniform(tf.shape(es_prob)) < es_prob, tf.float32)

             next_input = tf.concat([
                 tf.expand_dims(sampled_dx, axis=-1), tf.expand_dims(sampled_dy, axis=-1), sampled_eos
             ], axis=-1)

             outputs_ta = outputs_ta.write(step, next_input)
             return [step + 1, next_input, next_state_tuple, outputs_ta]

        _, _, final_state_tuple, outputs_ta = tf.while_loop(
            cond, body, loop_vars=[step, current_input, current_state_tuple, outputs_ta],
            maximum_iterations=max_output_steps
        )

        output_sequence_time_major = outputs_ta.stack()
        output_sequence = tf.transpose(output_sequence_time_major, [1, 0, 2])
        return output_sequence, final_state_tuple


    @tf.function
    def primed_sample(self, x_prime, x_prime_len, c_input, c_len, max_output_steps=1000, bias=0.0, temperature=1.0):

        batch_size = tf.shape(c_input)[0]
        alphabet_size = self.attention_values_dim

        c_input_safe = tf.clip_by_value(c_input, 0, alphabet_size - 1)
        attention_values = tf.one_hot(c_input_safe, alphabet_size, dtype=tf.float32)
        cell_constants = (attention_values, c_len)

        initial_state = self.attention_cell.get_initial_state(batch_size=batch_size, dtype=tf.float32)
        prime_max_time_dynamic = tf.shape(x_prime)[1]



        x_prime_time_major = tf.transpose(x_prime, [1, 0, 2])
        prime_time_mask = tf.sequence_mask(x_prime_len, maxlen=prime_max_time_dynamic, dtype=tf.bool)
        prime_time_mask_time_major = tf.transpose(prime_time_mask, [1, 0])

        priming_time = tf.constant(0, dtype=tf.int32)
        priming_state_tuple = initial_state

        def prime_cond(t, *_):
            return t < prime_max_time_dynamic

        def prime_body(t, current_state_tuple):
            x_prime_t = tf.gather(x_prime_time_major, t)
            _, [next_state_tuple_raw] = self.attention_cell(
                x_prime_t, [current_state_tuple], constants=cell_constants, training=False
            )
            current_mask_t = tf.gather(prime_time_mask_time_major, t)
            next_state_tuple = LSTMAttentionCellState._make(
                 tf.where(tf.expand_dims(current_mask_t, axis=-1), ns, cs) if ns.shape.rank > 1 else tf.where(current_mask_t, ns, cs)
                 for ns, cs in zip(next_state_tuple_raw, current_state_tuple)
            )
            return t + 1, next_state_tuple

        _, primed_state_tuple = tf.while_loop(
            prime_cond, prime_body, loop_vars=[priming_time, priming_state_tuple],
            maximum_iterations=prime_max_time_dynamic

        )

        last_indices = tf.maximum(0, x_prime_len - 1)
        batch_indices = tf.range(batch_size)
        gather_indices = tf.stack([batch_indices, last_indices], axis=-1)
        last_prime_input = tf.gather_nd(x_prime, gather_indices)

        output_sequence, final_state = self.sample(
            c_input=c_input, c_len=c_len, max_output_steps=max_output_steps,
            initial_input=last_prime_input, initial_state_tuple=primed_state_tuple,
            bias=bias, temperature=temperature
        )
        return output_sequence, final_state