import tensorflow as tf
import time
import os
import argparse
import logging
import pprint as pp
from datetime import datetime
import data_loader
from rnn_model import RNNModel
import drawing


parser = argparse.ArgumentParser(description='Train Handwriting Synthesis RNN')

parser.add_argument('--epochs', type=int, default=2000, help='Max number of training epochs')
parser.add_argument('--batch_size', type=int, default=32, help='Batch size per replica')
parser.add_argument('--learning_rate', type=float, default=0.0005, help='Initial learning rate')
parser.add_argument('--patience', type=int, default=20, help='Epochs patience for early stopping based on val_loss')

parser.add_argument('--lstm_size', type=int, default=200, help='Size of LSTM hidden states')
parser.add_argument('--output_mixture_components', type=int, default=20, help='Number of mixture components for output GMM')
parser.add_argument('--attention_mixture_components', type=int, default=10, help='Number of mixture components for attention')
parser.add_argument('--optimizer', type=str, default='adam', choices=['adam', 'rms'], help='Optimizer to use')
parser.add_argument('--grad_clip', type=float, default=5.0, help='Gradient clipping value (0 to disable)')
parser.add_argument('--log_interval', type=int, default=100, help='Interval for logging training progress')

parser.add_argument('--data_dir', type=str, default='data/processed', help='Directory with preprocessed .npy files')
parser.add_argument('--log_dir', type=str, default='./logs', help='Directory to save TensorBoard logs')
parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints', help='Directory to save checkpoints')

parser.add_argument('--use_tpu', action='store_true', default=False, help='Use TPU for training')

args = parser.parse_args()


if not os.path.isdir(args.log_dir):
    os.makedirs(args.log_dir)
date_str = datetime.now().strftime('%Y%m%d_%H%M%S')
log_file = os.path.join(args.log_dir, f'log_{date_str}.txt')
logging.basicConfig(level=logging.INFO,
                    format='[[%(asctime)s]] %(message)s',
                    datefmt='%m/%d/%Y %I:%M:%S %p',
                    handlers=[logging.FileHandler(log_file),
                              logging.StreamHandler()])
logging.info("--- Starting Training Run ---")
logging.info("Arguments: %s", pp.pformat(vars(args)))


strategy = None
if args.use_tpu:
    logging.info("Attempting to connect to TPU...")
    try:
        resolver = tf.distribute.cluster_resolver.TPUClusterResolver(tpu='local')
        tf.config.experimental_connect_to_cluster(resolver)
        tf.tpu.experimental.initialize_tpu_system(resolver)
        strategy = tf.distribute.TPUStrategy(resolver)
        logging.info('TPU initialized successfully.')
        logging.info("All devices: %s", tf.config.list_logical_devices('TPU'))
    except Exception as e:
        logging.error(f"Error connecting to TPU: {e}", exc_info=True)
        logging.warning("Falling back to CPU/GPU strategy.")
        strategy = tf.distribute.get_strategy()
else:
    strategy = tf.distribute.get_strategy()

logging.info(f"Running with {strategy.num_replicas_in_sync} replicas.")
GLOBAL_BATCH_SIZE = args.batch_size * strategy.num_replicas_in_sync
logging.info(f"Global batch size: {GLOBAL_BATCH_SIZE}")
logging.info(f"Per-replica batch size: {args.batch_size}")


logging.info("--- Loading Data ---")


VAL_BATCH_SIZE = GLOBAL_BATCH_SIZE
train_dataset, val_dataset = data_loader.get_datasets(
    args.data_dir, GLOBAL_BATCH_SIZE, VAL_BATCH_SIZE
)


train_dist_dataset = strategy.experimental_distribute_dataset(train_dataset)
val_dist_dataset = strategy.experimental_distribute_dataset(val_dataset)
logging.info("Datasets distributed.")


logging.info("--- Initializing Model ---")
with strategy.scope():

    model = RNNModel(
        lstm_size=args.lstm_size,
        num_attn_mixture_components=args.attention_mixture_components,
        attention_values_dim=len(drawing.alphabet),
        num_output_mixture_components=args.output_mixture_components
    )





    model.summary(print_fn=logging.info)


    if args.optimizer == 'adam':

        optimizer = tf.keras.optimizers.AdamW(learning_rate=args.learning_rate)
    elif args.optimizer == 'rms':

        optimizer = tf.keras.optimizers.RMSprop(learning_rate=args.learning_rate, rho=0.9, momentum=0.9)
    else:
        raise ValueError("Optimizer must be 'adam' or 'rms'")
    logging.info(f"Using optimizer: {args.optimizer}")



    @tf.function
    def compute_loss(labels, predictions, input_lengths):

        loss = RNNModel.nll_loss(
            y_true=labels,
            y_pred_params=predictions,
            sequence_lengths=input_lengths,
            num_output_mixture_components=args.output_mixture_components
        )


        scaled_loss = loss / strategy.num_replicas_in_sync
        return scaled_loss, loss


    train_loss_metric = tf.keras.metrics.Mean(name='train_loss')
    val_loss_metric = tf.keras.metrics.Mean(name='val_loss')


checkpoint = tf.train.Checkpoint(optimizer=optimizer, model=model)
checkpoint_manager = tf.train.CheckpointManager(
    checkpoint, args.checkpoint_dir, max_to_keep=3
)

if checkpoint_manager.latest_checkpoint:
    checkpoint.restore(checkpoint_manager.latest_checkpoint)
    logging.info(f"Restored from {checkpoint_manager.latest_checkpoint}")
else:
    logging.info("Initializing from scratch.")



@tf.function
def distributed_train_step(dist_inputs):

    def train_step(inputs):
        batch_inputs, batch_labels = inputs
        x_input, x_len, c_input, c_len = batch_inputs

        with tf.GradientTape() as tape:
            predictions, _ = model(batch_inputs, training=True)
            scaled_loss, per_replica_loss = compute_loss(batch_labels, predictions, x_len)

        gradients = tape.gradient(scaled_loss, model.trainable_variables)

        if args.grad_clip > 0:
            gradients, _ = tf.clip_by_global_norm(gradients, args.grad_clip)

        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        return per_replica_loss


    per_replica_losses = strategy.run(train_step, args=(dist_inputs,))

    total_loss = strategy.reduce(tf.distribute.ReduceOp.SUM, per_replica_losses, axis=None)

    return total_loss / strategy.num_replicas_in_sync



@tf.function
def distributed_val_step(dist_inputs):

    def val_step(inputs):
        batch_inputs, batch_labels = inputs
        x_input, x_len, c_input, c_len = batch_inputs

        predictions, _ = model(batch_inputs, training=False)
        _, per_replica_loss = compute_loss(batch_labels, predictions, x_len)
        return per_replica_loss


    per_replica_losses = strategy.run(val_step, args=(dist_inputs,))

    total_loss = strategy.reduce(tf.distribute.ReduceOp.SUM, per_replica_losses, axis=None)

    return total_loss / strategy.num_replicas_in_sync



logging.info("--- Starting Training ---")
best_val_loss = float('inf')
patience_counter = 0

for epoch in range(args.epochs):
    epoch_start_time = time.time()
    logging.info(f"Starting Epoch {epoch + 1}/{args.epochs}")


    train_loss_metric.reset_state()
    val_loss_metric.reset_state()


    step = 0
    for batch_data in train_dist_dataset:
        step_start_time = time.time()
        batch_loss = distributed_train_step(batch_data)
        train_loss_metric.update_state(batch_loss)
        step_duration = time.time() - step_start_time

        if step % args.log_interval == 0:
             logging.info(f"Epoch {epoch+1} Step {step} Train Loss: {train_loss_metric.result():.4f} ({step_duration:.2f} sec/step)")
        step += 1

    logging.info(f"Epoch {epoch+1} Average Training Loss: {train_loss_metric.result():.4f}")


    val_step = 0
    for batch_data in val_dist_dataset:
        val_batch_loss = distributed_val_step(batch_data)
        val_loss_metric.update_state(val_batch_loss)
        val_step += 1

    current_val_loss = val_loss_metric.result()
    epoch_duration = time.time() - epoch_start_time
    logging.info(f"Epoch {epoch+1} Validation Loss: {current_val_loss:.4f}")
    logging.info(f"Epoch {epoch+1} Time: {epoch_duration:.2f} secs\n")


    if current_val_loss < best_val_loss:
        best_val_loss = current_val_loss
        patience_counter = 0

        save_path = checkpoint_manager.save()
        logging.info(f"Validation loss improved. Saving checkpoint for epoch {epoch+1} at {save_path}")
    else:
        patience_counter += 1
        logging.info(f"Validation loss did not improve. Patience: {patience_counter}/{args.patience}")

    if patience_counter >= args.patience:
        logging.info(f"Early stopping triggered after epoch {epoch + 1}.")
        break

logging.info("--- Training Finished ---")
logging.info(f"Best Validation Loss: {best_val_loss:.4f}")