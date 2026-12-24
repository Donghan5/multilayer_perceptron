"""Split a dataset at random into train.csv and validation.csv."""

import argparse
import random
import sys

TRAIN_FILE = "train.csv"
VALIDATION_FILE = "validation.csv"


def ratio(text):
    value = float(text)
    if not 0 < value < 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1, both excluded")
    return value


def write_lines(path, lines):
    with open(path, "w") as file:
        file.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("dataset", help="CSV file to split")
    parser.add_argument("--ratio", type=ratio, default=0.8, help="share of the training data")
    parser.add_argument("--seed", type=int, default=42,
                        help="seed of the random numbers, -1 for a different split every time")
    args = parser.parse_args()

    try:
        with open(args.dataset) as file:
            lines = [line.strip() for line in file if line.strip()]
    except OSError as error:
        sys.exit(f"Error: cannot read {args.dataset}: {error.strerror}.")
    if args.seed != -1:
        random.seed(args.seed)
    random.shuffle(lines)
    middle = int(len(lines) * args.ratio)
    if middle in (0, len(lines)):
        sys.exit("Error: one of the two parts would be empty.")
    write_lines(TRAIN_FILE, lines[:middle])
    write_lines(VALIDATION_FILE, lines[middle:])
    print(f"{TRAIN_FILE}: {middle} rows, {VALIDATION_FILE}: {len(lines) - middle} rows")


if __name__ == "__main__":
    main()
