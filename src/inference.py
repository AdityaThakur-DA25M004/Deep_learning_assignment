import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from ann.neural_network import NeuralNetwork
from utils.data_loader import DataLoader, load_data, one_hot
from utils.metrics import evaluate_model as compute_metrics


def parse_arguments():
    parser = argparse.ArgumentParser(description="Run inference on test set")

    parser.add_argument("--model_path",      type=str,   default="src/best_model.npy")
    parser.add_argument("-d",  "--dataset",  type=str,   default="mnist",
                        choices=["mnist", "fashion_mnist"])
    parser.add_argument("-b",  "--batch_size", type=int, default=32)
    parser.add_argument("-nhl","--num_layers", type=int, default=2)
    parser.add_argument("-sz", "--hidden_size",type=int, nargs="+", default=[128, 64])
    parser.add_argument("-a",  "--activation", type=str, default="relu",
                        choices=["sigmoid", "tanh", "relu", "leaky_relu"])
    parser.add_argument("-l",  "--loss",       type=str, default="cross_entropy",
                        choices=["mse", "cross_entropy"])
    parser.add_argument("-lr", "--learning_rate", type=float, default=0.001)
    parser.add_argument("-o",  "--optimizer",  type=str, default="adam",
                        choices=["sgd", "momentum", "nag", "rmsprop", "adam", "nadam"])
    parser.add_argument("-wd", "--weight_decay",  type=float, default=0.0)
    parser.add_argument("-wi", "--weight_init",   type=str,   default="xavier",
                        choices=["random", "xavier", "he", "zeros"])
    parser.add_argument("-gc", "--gradient_clip", type=float, default=0.0)
    parser.add_argument("-w_p","--wandb_project", type=str,   default="da6401_assignment_1")

    args = parser.parse_args()

    # Auto-load architecture from best_config.json if it exists
    # so the model is always rebuilt with the correct saved architecture
    config_path = args.model_path.replace(".npy", "").replace("best_model", "best_config") + ".json"
    if not os.path.exists(config_path):
        # try sibling path
        config_path = os.path.join(os.path.dirname(args.model_path), "best_config.json")

    if os.path.exists(config_path):
        with open(config_path) as f:
            cfg = json.load(f)
        args.hidden_size  = cfg.get("hidden_sizes",  args.hidden_size)
        args.activation   = cfg.get("activation",    args.activation)
        args.loss         = cfg.get("loss",          args.loss)
        args.weight_init  = cfg.get("weight_init",   args.weight_init)
        args.optimizer    = cfg.get("optimizer",     args.optimizer)
        args.learning_rate= cfg.get("learning_rate", args.learning_rate)
        args.weight_decay = cfg.get("weight_decay",  args.weight_decay)
        print(f"Loaded architecture from {config_path}")

    if len(args.hidden_size) != args.num_layers:
        args.num_layers = len(args.hidden_size)

    args.input_size  = 784
    args.output_size = 10
    args.epochs      = 1
    return args


def load_model(model_path, args):
    try:
        model        = NeuralNetwork(args)
        weights_data = np.load(model_path, allow_pickle=True).item()
        model.set_weights(weights_data)
        print(f"Model loaded from: {model_path}")
        return model
    except FileNotFoundError:
        print(f"ERROR: Model file not found at {model_path}")
        return None
    except Exception as e:
        print(f"ERROR: Failed to load model: {e}")
        return None


def evaluate_model(model, x_test, y_test, batch_size=32):
    if y_test.ndim == 1:
        y_test_oh     = one_hot(y_test, num_classes=10)
        y_test_labels = y_test
    else:
        y_test_oh     = y_test
        y_test_labels = np.argmax(y_test, axis=1)

    test_loader = DataLoader(x_test, y_test_oh, batch_size=batch_size, shuffle=False)
    all_logits, all_preds, all_losses = [], [], []

    for x_batch, y_batch in test_loader:
        logits = model.forward(x_batch)
        all_logits.append(logits)
        all_losses.append(model.compute_loss(logits, y_batch))
        all_preds.extend(np.argmax(logits, axis=1))

    preds_arr = np.array(all_preds)
    metrics   = compute_metrics(preds_arr, y_test_labels, num_classes=10)

    return {
        "logits":           np.vstack(all_logits),
        "loss":             float(np.mean(all_losses)),
        "accuracy":         metrics["accuracy"],
        "f1":               metrics["f1"],
        "precision":        metrics["precision"],
        "recall":           metrics["recall"],
        "confusion_matrix": metrics["confusion_matrix"],
    }


def main():
    args = parse_arguments()
    print("=" * 60)
    print(f"Dataset: {args.dataset} | Model: {args.model_path}")
    print(f"Architecture: {args.hidden_size} | Activation: {args.activation}")
    print("=" * 60)

    _, _, x_test, _, _, y_test = load_data(args.dataset)

    model = load_model(args.model_path, args)
    if model is None:
        return None

    results = evaluate_model(model, x_test, y_test, batch_size=args.batch_size)

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Loss:      {results['loss']:.6f}")
    print(f"Accuracy:  {results['accuracy']:.6f}")
    print(f"Precision: {results['precision']:.6f}")
    print(f"Recall:    {results['recall']:.6f}")
    print(f"F1-Score:  {results['f1']:.6f}")
    print("=" * 60)
    return results


if __name__ == "__main__":
    main()