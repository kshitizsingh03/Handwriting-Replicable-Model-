import tensorflow as tf
import numpy as np
import svgwrite
import argparse
import drawing
from rnn_model import RNNModel


parser = argparse.ArgumentParser(description='Generate Handwriting using Trained RNN Model')
parser.add_argument('text', type=str, help='The text lines to synthesize, separated by newline character (\\n).')
parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints', help='Directory containing trained checkpoints.')
parser.add_argument('--output_file', type=str, default='./results/output.svg', help='Output SVG filename.')

parser.add_argument('--lstm_size', type=int, default=200, help='Size of LSTM hidden states')
parser.add_argument('--output_mixture_components', type=int, default=20, help='Number of mixture components for output GMM')
parser.add_argument('--attention_mixture_components', type=int, default=10, help='Number of mixture components for attention')

parser.add_argument('--max_output_len', type=int, default=1500, help='Maximum number of stroke points per line.')
parser.add_argument('--temperature', type=float, default=0.25, help='Sampling temperature (0=deterministic, >0=random).')
parser.add_argument('--bias', type=float, default=0.0, help='Sampling bias (applied additively to pi logits).')

parser.add_argument('--style_file_strokes', type=str, default=None, help='Path to .npy style stroke file for priming.')
parser.add_argument('--style_file_chars', type=str, default=None, help='Path to .npy style character file for priming.')

parser.add_argument('--line_width', type=float, default=2.0, help='Stroke width in the SVG output.')
parser.add_argument('--line_color', type=str, default='black', help='Stroke color in the SVG output.')
parser.add_argument('--scale_factor', type=float, default=1.5, help='Scaling factor for strokes in SVG.')


args = parser.parse_args()

class Hand(object):
    def __init__(self, checkpoint_dir, model_args):
        self.model_args = model_args
        self.checkpoint_dir = checkpoint_dir
        self.model = self._load_model()

    def _load_model(self):
        print("--- Loading Model ---")

        model = RNNModel(
            lstm_size=self.model_args['lstm_size'],
            num_attn_mixture_components=self.model_args['attention_mixture_components'],
            attention_values_dim=len(drawing.alphabet),
            num_output_mixture_components=self.model_args['output_mixture_components']
        )


        dummy_x = tf.zeros((1, 1, 3), dtype=tf.float32)
        dummy_x_len = tf.constant([1], dtype=tf.int32)
        dummy_c = tf.zeros((1, 10), dtype=tf.int32)
        dummy_c_len = tf.constant([10], dtype=tf.int32)
        try:
             _ = model((dummy_x, dummy_x_len, dummy_c, dummy_c_len), training=False)
             print("Model built successfully with dummy data for weight loading.")
        except Exception as e:
             print(f"Warning: Could not pre-build model with dummy data: {e}")



        checkpoint = tf.train.Checkpoint(model=model)
        latest_ckpt = tf.train.latest_checkpoint(self.checkpoint_dir)
        if latest_ckpt:
            status = checkpoint.restore(latest_ckpt)
            status.expect_partial()
            print(f"Model restored from {latest_ckpt}")
        else:
            raise FileNotFoundError(f"No checkpoint found in {self.checkpoint_dir}")
        return model

    def write(self, filename, lines, bias=0.0, temperature=0.25, style_strokes=None, style_chars=None,
              stroke_color='black', stroke_width=2.0, scale_factor=1.5, max_output_len=1500):


        num_samples = len(lines)
        chars_list = []
        chars_len_list = []
        max_c_len_batch = 0


        x_prime = None
        x_prime_len = None
        if style_strokes is not None and style_chars is not None:
            print("Using style priming...")

            if style_strokes.shape[0] != num_samples:
                 style_strokes = np.tile(style_strokes, [num_samples // style_strokes.shape[0] +1 , 1, 1])[:num_samples]

                 style_strokes_len = np.array([len(s[~np.all(s == 0.0, axis=1)]) for s in style_strokes], dtype=np.int32)

            if style_chars.shape[0] != num_samples:
                 style_chars = np.tile(style_chars, [num_samples // style_chars.shape[0] + 1, 1])[:num_samples]
                 style_chars_len = np.array([len(c[c != 0]) for c in style_chars], dtype=np.int32)



            for i, line in enumerate(lines):
                 encoded_line = np.array(drawing.encode_ascii(line), dtype=np.int32)

                 combined_chars = np.concatenate([style_chars[i][style_chars[i] != 0], encoded_line])
                 chars_list.append(combined_chars)
                 chars_len_list.append(len(combined_chars))
                 max_c_len_batch = max(max_c_len_batch, len(combined_chars))

            x_prime = tf.constant(style_strokes, dtype=tf.float32)

            x_prime_len = tf.constant(style_strokes_len, dtype=tf.int32)


        else:

             for line in lines:
                 encoded = np.array(drawing.encode_ascii(line), dtype=np.int32)
                 chars_list.append(encoded)
                 chars_len_list.append(len(encoded))
                 max_c_len_batch = max(max_c_len_batch, len(encoded))


        chars_padded = tf.keras.preprocessing.sequence.pad_sequences(
            chars_list, maxlen=max_c_len_batch, padding='post', value=0
        )
        c_input = tf.constant(chars_padded, dtype=tf.int32)
        c_len = tf.constant(chars_len_list, dtype=tf.int32)


        print("--- Generating Strokes ---")
        if x_prime is not None:
             print("Running primed sampling...")
             strokes_sequence, _ = self.model.primed_sample(
                 x_prime=x_prime,
                 x_prime_len=x_prime_len,
                 c_input=c_input,
                 c_len=c_len,
                 max_output_steps=max_output_len,
                 bias=bias,
                 temperature=temperature
             )
        else:
             print("Running unprimed sampling...")
             strokes_sequence, _ = self.model.sample(
                 c_input=c_input,
                 c_len=c_len,
                 max_output_steps=max_output_len,
                 bias=bias,
                 temperature=temperature
             )


        generated_offsets_batch = strokes_sequence.numpy()


        final_strokes_list = []
        for i in range(num_samples):
            offsets = generated_offsets_batch[i]


            eos_indices = np.where(offsets[:, 2] > 0.5)[0]
            first_eos_idx = eos_indices[-1] if len(eos_indices) > 0 else len(offsets)

            valid_offsets = offsets[:first_eos_idx + 1]

            valid_offsets = valid_offsets[~np.all(valid_offsets == 0.0, axis=1)]
            final_strokes_list.append(valid_offsets)


        print(f"Generated {len(final_strokes_list)} stroke sequences.")
        self._draw(filename, final_strokes_list, lines, stroke_color, stroke_width, scale_factor)

    def _draw(self, filename, strokes_list, lines, stroke_color, stroke_width, scale_factor):
        if len(strokes_list) != len(lines):
            print(f"Warning: Mismatch between number of generated strokes ({len(strokes_list)}) and lines ({len(lines)}). Drawing only available strokes.")

        line_height = 60
        view_width = 1000

        view_height = line_height * (len(strokes_list) + 1)

        dwg = svgwrite.Drawing(filename=filename, profile='tiny')
        dwg.viewbox(width=view_width, height=view_height)
        dwg.add(dwg.rect(insert=(0, 0), size=(view_width, view_height), fill='white'))

        initial_coord = np.array([view_width / 10.0, line_height * 0.75 ])

        for i, offsets in enumerate(strokes_list):
            line = lines[i] if i < len(lines) else ""

            if not line or len(offsets) < 2:
                 print(f"Skipping drawing for line {i+1} (empty line or too few points: {len(offsets)})")
                 initial_coord[1] += line_height
                 continue


            offsets[:, :2] *= scale_factor


            strokes = drawing.offsets_to_coords(offsets)


            strokes = drawing.denoise(strokes)



            strokes[:, 1] *= -1
            min_coords = strokes[:, :2].min(axis=0)
            strokes[:, :2] -= min_coords
            strokes[:, :2] += initial_coord


            stroke_width_actual = strokes[:, 0].max() - strokes[:, 0].min()
            current_x_offset = (view_width - stroke_width_actual) / 2.0 - initial_coord[0]



            path_data = "M{:.2f},{:.2f} ".format(strokes[0, 0], strokes[0, 1])
            prev_eos = offsets[0, 2]

            for k in range(1, len(strokes)):
                x, y = strokes[k, :2]
                eos = strokes[k, 2]


                cmd = 'M' if prev_eos > 0.5 else 'L'
                path_data += "{}{:.2f},{:.2f} ".format(cmd, x, y)
                prev_eos = eos

            path = svgwrite.path.Path(d=path_data.strip())
            path = path.stroke(color=stroke_color, width=stroke_width, linecap='round').fill("none")
            dwg.add(path)


            initial_coord[1] += line_height

        dwg.save()
        print(f"Handwriting saved to {filename}")


if __name__ == '__main__':

    model_args_dict = {
        'lstm_size': args.lstm_size,
        'attention_mixture_components': args.attention_mixture_components,
        'output_mixture_components': args.output_mixture_components,
    }
    hand = Hand(args.checkpoint_dir, model_args_dict)


    input_lines = args.text.split('\\n')


    style_data_strokes = None
    style_data_chars = None
    if args.style_file_strokes and args.style_file_chars:
        try:
            style_data_strokes = np.load(args.style_file_strokes, allow_pickle=True).astype(np.float32)
            style_data_chars = np.load(args.style_file_chars, allow_pickle=True).astype(np.int32)

            if style_data_strokes.ndim == 2: style_data_strokes = style_data_strokes[np.newaxis,...]
            if style_data_chars.ndim == 1: style_data_chars = style_data_chars[np.newaxis,...]

        except Exception as e:
            print(f"Error loading style files: {e}. Proceeding without style.")
            style_data_strokes = None
            style_data_chars = None


    hand.write(
        filename=args.output_file,
        lines=input_lines,
        bias=args.bias,
        temperature=args.temperature,
        style_strokes=style_data_strokes,
        style_chars=style_data_chars,
        stroke_color=args.line_color,
        stroke_width=args.line_width,
        scale_factor=args.scale_factor,
        max_output_len=args.max_output_len
    )