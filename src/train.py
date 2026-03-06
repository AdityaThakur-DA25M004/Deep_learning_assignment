import argparse
import json
import os
import sys

# Ensure src/ is in path so ann/ and utils/ are importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import wandb

from ann.neural_network import NeuralNetwork
from utils.data_loader import (DataLoader, get_class_distribution,
                                get_sample_images, load_data, one_hot)
from utils.metrics import evaluate_model, print_metrics

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
MODELS_DIR   = os.path.join(PROJECT_ROOT, "src")


def set_seed(seed=42):
    np.random.seed(seed)


def log_data_exploration(x_train, y_train, dataset_name):
    FASHION_LABELS = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
                      "Sandal", "Shirt", "Sneaker", "Bag", "Ankle Boot"]
    class_names = FASHION_LABELS if dataset_name == "fashion_mnist" else [str(i) for i in range(10)]

    sample_images, _ = get_sample_images(x_train, y_train, samples_per_class=5, num_classes=10)
    img_table = wandb.Table(columns=["class_id", "class_name", "image"])
    for class_id, images in sample_images.items():
        for img in images:
            img_table.add_data(class_id, class_names[class_id],
                               wandb.Image(img.reshape(28, 28),
                                           caption=f"Class {class_id}: {class_names[class_id]}"))
    wandb.log({"data_exploration/sample_images": img_table})

    distribution, percentages = get_class_distribution(y_train, num_classes=10)
    dist_table = wandb.Table(columns=["class_id", "class_name", "count", "percentage"])
    for cid in range(10):
        dist_table.add_data(cid, class_names[cid], int(distribution[cid]),
                            round(float(percentages[cid]), 2))
    wandb.log({"data_exploration/class_distribution": wandb.plot.bar(
        dist_table, "class_name", "count", title="Class Distribution -- Training Set")})


def log_gradient_norms(model, epoch):
    log_dict = {"epoch": epoch}
    for layer_idx, norms in model.gradient_norms.items():
        if norms:
            log_dict[f"gradient/layer_{layer_idx}_norm_mean"] = float(np.mean(norms))
            log_dict[f"gradient/layer_{layer_idx}_norm_max"]  = float(np.max(norms))
    wandb.log(log_dict)


def log_per_neuron_gradients(model, global_step, num_neurons=5):
    if global_step >= 50:
        return
    first_layer = model.layers[0]
    if first_layer.grad_W is None:
        return
    log_dict = {"global_step": global_step}
    n = min(num_neurons, first_layer.grad_W.shape[1])
    for i in range(n):
        log_dict[f"symmetry/layer0_neuron{i}_grad"] = float(
            np.mean(np.abs(first_layer.grad_W[:, i])))
    wandb.log(log_dict)


def log_dead_neurons(model, x_probe):
    dead_info = model.get_dead_neurons(x_probe, threshold=0.01)
    if not dead_info:
        return
    log_dict = {}
    for layer_idx, info in dead_info.items():
        total = len(info["activation_rates"])
        log_dict[f"dead_neurons/layer_{layer_idx}_count"] = info["num_dead"]
        if total > 0:
            log_dict[f"dead_neurons/layer_{layer_idx}_pct"] = info["num_dead"] / total * 100.0
    wandb.log(log_dict)


def log_loss_comparison(epoch, train_loss, val_loss, loss_fn_name):
    wandb.log({
        "loss_comparison/epoch":      epoch,
        "loss_comparison/train_loss": float(train_loss),
        "loss_comparison/val_loss":   float(val_loss),
        "loss_function":              loss_fn_name,
    })


def log_global_performance(train_acc, val_acc, test_acc):
    wandb.log({
        "performance/final_train_accuracy": float(train_acc),
        "performance/final_val_accuracy":   float(val_acc),
        "performance/test_accuracy":        float(test_acc),
    })
    wandb.run.summary["train_accuracy"] = float(train_acc)
    wandb.run.summary["val_accuracy"]   = float(val_acc)
    wandb.run.summary["test_accuracy"]  = float(test_acc)


def log_confusion_matrix(test_preds, test_labels, class_names):
    wandb.log({
        "error_analysis/confusion_matrix": wandb.plot.confusion_matrix(
            probs=None,
            y_true=test_labels.tolist(),
            preds=test_preds.tolist(),
            class_names=class_names,
        )
    })


sweep_config = {
    "method": "bayes",
    "metric": {"name": "val/accuracy", "goal": "maximize"},
    "parameters": {
        "learning_rate":   {"distribution": "log_uniform_values", "min": 1e-4, "max": 1e-2},
        "batch_size":      {"values": [16, 32, 64, 128]},
        "optimizer":       {"values": ["sgd", "momentum", "nag", "rmsprop", "adam", "nadam"]},
        "activation":      {"values": ["sigmoid", "tanh", "relu"]},
        "weight_init":     {"values": ["random", "xavier"]},
        "hidden_size_cfg": {"values": ["128", "128-64", "128-32", "128-64-32",
                                       "128-128-64", "64-64-64", "64-32"]},
        "weight_decay":    {"values": [0.0, 1e-4, 1e-3]},
        "loss":            {"values": ["cross_entropy", "mse"]},
    },
}


def sweep_train():
    with wandb.init() as run:
        cfg         = wandb.config
        hidden_size = [int(x) for x in cfg.hidden_size_cfg.split("-")]

        class SweepArgs:
            pass

        args = SweepArgs()
        args.dataset        = "mnist"
        args.epochs         = 20
        args.batch_size     = cfg.batch_size
        args.loss           = cfg.loss
        args.optimizer      = cfg.optimizer
        args.learning_rate  = cfg.learning_rate
        args.weight_decay   = cfg.weight_decay
        args.hidden_size    = hidden_size
        args.num_layers     = len(hidden_size)
        wandb.config.update({"num_layers": args.num_layers}, allow_val_change=True)
        args.activation     = cfg.activation
        args.weight_init    = cfg.weight_init
        args.gradient_clip  = 1.0
        args.wandb_project  = run.project
        args.model_save_path = "models"
        args.input_size     = 784
        args.output_size    = 10
        train_inner(args, run_already_init=True)


def run_sweep(project_name, sweep_count=100):
    sweep_id = wandb.sweep(sweep_config, project=project_name)
    wandb.agent(sweep_id, function=sweep_train, count=sweep_count)


def train_inner(args, run_already_init=False):
    set_seed(42)

    if not run_already_init:
        wandb.init(
            project=args.wandb_project,
            config={
                "dataset":          args.dataset,
                "epochs":           args.epochs,
                "batch_size":       args.batch_size,
                "loss":             args.loss,
                "optimizer":        args.optimizer,
                "learning_rate":    args.learning_rate,
                "weight_decay":     args.weight_decay,
                "gradient_clip":    args.gradient_clip,
                "num_hidden_layers": args.num_layers,
                "hidden_sizes":     args.hidden_size,
                "activation":       args.activation,
                "weight_init":      args.weight_init,
            },
            tags=[args.dataset, args.optimizer, args.activation, args.weight_init],
        )

    x_train, x_val, x_test, y_train, y_val, y_test = load_data(args.dataset)
    y_train_oh = one_hot(y_train, num_classes=10)
    y_val_oh   = one_hot(y_val,   num_classes=10)
    y_test_oh  = one_hot(y_test,  num_classes=10)

    train_loader = DataLoader(x_train, y_train_oh, batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(x_val,   y_val_oh,   batch_size=args.batch_size, shuffle=False)
    test_loader  = DataLoader(x_test,  y_test_oh,  batch_size=args.batch_size, shuffle=False)
    val_probe    = x_val[:256]

    FASHION_LABELS = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
                      "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
    class_names = FASHION_LABELS if args.dataset == "fashion_mnist" else [str(i) for i in range(10)]

    log_data_exploration(x_train, y_train, args.dataset)

    model            = NeuralNetwork(args)
    best_val_f1      = 0.0
    best_val_acc     = 0.0
    best_epoch       = 0
    patience         = 20
    patience_counter = 0
    global_step      = 0

    for epoch in range(args.epochs):
        for k in model.gradient_norms:
            model.gradient_norms[k] = []
        for k in model.activation_stats:
            model.activation_stats[k] = []

        train_losses       = []
        train_preds        = []
        train_labels_list  = []

        for x_batch, y_batch in train_loader:
            loss = model.train_step(x_batch, y_batch)
            train_losses.append(loss)
            log_per_neuron_gradients(model, global_step)
            global_step += 1
            train_preds.extend(np.argmax(model.last_output, axis=1))
            train_labels_list.extend(np.argmax(y_batch, axis=1))

        val_preds       = []
        val_labels_list = []
        val_losses      = []
        for x_batch, y_batch in val_loader:
            logits = model.forward(x_batch)
            val_losses.append(model.compute_loss(logits, y_batch))
            val_preds.extend(np.argmax(logits, axis=1))
            val_labels_list.extend(np.argmax(y_batch, axis=1))

        train_metrics = evaluate_model(np.array(train_preds), np.array(train_labels_list))
        val_metrics   = evaluate_model(np.array(val_preds),   np.array(val_labels_list))
        train_loss    = float(np.mean(train_losses))
        val_loss      = float(np.mean(val_losses))

        if val_metrics["f1"] > best_val_f1:
            best_val_f1      = val_metrics["f1"]
            best_val_acc     = val_metrics["accuracy"]
            best_epoch       = epoch
            patience_counter = 0
            os.makedirs(MODELS_DIR, exist_ok=True)
            model.save(os.path.join(MODELS_DIR, "best_model.npy"),
                       os.path.join(MODELS_DIR, "best_config.json"))
        else:
            patience_counter += 1

        wandb.log({
            "epoch":           epoch,
            "train/loss":      train_loss,
            "train/accuracy":  train_metrics["accuracy"],
            "train/precision": train_metrics["precision"],
            "train/recall":    train_metrics["recall"],
            "train/f1":        train_metrics["f1"],
            "val/loss":        val_loss,
            "val/accuracy":    val_metrics["accuracy"],
            "val/precision":   val_metrics["precision"],
            "val/recall":      val_metrics["recall"],
            "val/f1":          val_metrics["f1"],
        })
        log_loss_comparison(epoch, train_loss, val_loss, args.loss)
        log_gradient_norms(model, epoch)
        log_dead_neurons(model, val_probe)

        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{args.epochs} | "
                  f"Train Loss: {train_loss:.4f} Val Loss: {val_loss:.4f} | "
                  f"Train Acc: {train_metrics['accuracy']:.4f} Val Acc: {val_metrics['accuracy']:.4f}")

        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch + 1}")
            break

    # Load best checkpoint
    checkpoint_path   = os.path.join(MODELS_DIR, "best_model.npy")
    checkpoint_config = os.path.join(MODELS_DIR, "best_config.json")
    if os.path.exists(checkpoint_path) and os.path.exists(checkpoint_config):
        with open(checkpoint_config) as f:
            saved_config = json.load(f)
        args.hidden_size = saved_config["hidden_sizes"]
        args.num_layers  = len(args.hidden_size)
        model = NeuralNetwork(args)
        model.load_weights(checkpoint_path)

    # Test
    test_preds_list  = []
    test_labels_list = []
    for x_batch, y_batch in test_loader:
        logits = model.forward(x_batch)
        test_preds_list.extend(np.argmax(logits, axis=1))
        test_labels_list.extend(np.argmax(y_batch, axis=1))

    test_preds_arr  = np.array(test_preds_list)
    test_labels_arr = np.array(test_labels_list)
    test_metrics    = evaluate_model(test_preds_arr, test_labels_arr)
    print_metrics(test_metrics, "Test")

    wandb.log({
        "test/accuracy":  test_metrics["accuracy"],
        "test/precision": test_metrics["precision"],
        "test/recall":    test_metrics["recall"],
        "test/f1":        test_metrics["f1"],
    })

    log_global_performance(float(train_metrics["accuracy"]), best_val_acc, test_metrics["accuracy"])
    log_confusion_matrix(test_preds_arr, test_labels_arr, class_names)

    # Always save to src/
    os.makedirs("src", exist_ok=True)
    model.save("src/best_model.npy", "src/best_config.json")

    if not run_already_init:
        wandb.finish()

    return model, test_metrics


def train(args):
    return train_inner(args, run_already_init=False)


def parse_arguments():
    parser = argparse.ArgumentParser(description="Train MLP on MNIST / Fashion-MNIST")

    parser.add_argument("-d",   "--dataset",        type=str,   default="mnist",
                        choices=["mnist", "fashion_mnist"])
    parser.add_argument("-e",   "--epochs",         type=int,   default=50)
    parser.add_argument("-b",   "--batch_size",     type=int,   default=32)
    parser.add_argument("-l",   "--loss",           type=str,   default="cross_entropy",
                        choices=["mse", "cross_entropy"])
    parser.add_argument("-o",   "--optimizer",      type=str,   default="adam",
                        choices=["sgd", "momentum", "nag", "rmsprop", "adam", "nadam"])
    parser.add_argument("-lr",  "--learning_rate",  type=float, default=0.001)
    parser.add_argument("-wd",  "--weight_decay",   type=float, default=0.0)
    parser.add_argument("-nhl", "--num_layers",     type=int,   default=2)
    parser.add_argument("-sz",  "--hidden_size",    type=int,   nargs="+", default=[128, 64])
    parser.add_argument("-a",   "--activation",     type=str,   default="relu",
                        choices=["sigmoid", "tanh", "relu", "leaky_relu"])
    parser.add_argument("-wi",  "--weight_init",    type=str,   default="xavier",
                        choices=["random", "xavier", "he", "zeros"])
    parser.add_argument("-gc",  "--gradient_clip",  type=float, default=0.0)
    parser.add_argument("-w_p", "--wandb_project",  type=str,   default="da6401_assignment_1")
    parser.add_argument("--model_save_path",        type=str,   default="models")
    parser.add_argument("--sweep",                  action="store_true")
    parser.add_argument("--sweep_count",            type=int,   default=100)

    args = parse_arguments_post(parser.parse_args())
    return args


def parse_arguments_post(args):
    if len(args.hidden_size) != args.num_layers:
        raise ValueError(
            f"--num_layers ({args.num_layers}) must match len(--hidden_size) "
            f"({len(args.hidden_size)}). Example: -nhl 3 -sz 128 128 64"
        )
    args.input_size  = 784
    args.output_size = 10
    return args


def main():
    args = parse_arguments()
    if args.sweep:
        run_sweep(args.wandb_project, sweep_count=args.sweep_count)
    else:
        train(args)


if __name__ == "__main__":
    main()