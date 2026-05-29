import argparse
from typing import Tuple, Dict, List, NewType
from shutil import copy
import random
from os import makedirs
import os
import pathlib
import logging
import glob

parser = argparse.ArgumentParser(
    prog="prepare",
    description="Prepare data",
)

parser.add_argument("--train", type=float, default=0.6)
parser.add_argument("--val", type=float, default=0.2)
parser.add_argument("--test", type=float, default=0.2)
parser.add_argument("-i", "--input", type=pathlib.Path, required=True)
parser.add_argument("-o", "--output", type=pathlib.Path, required=True)

ImageCollection = NewType("ImageCollection", Dict[str, List[str]])


def find_images(path) -> ImageCollection:
    label2images = {}

    for imagepath in glob.glob(str(path) + "/*/*.jpg"):
        label = os.path.basename(os.path.dirname(imagepath))

        if os.path.isfile(imagepath):
            label2images.setdefault(label, []).append(imagepath)

    return label2images


def split_collection(
    images: ImageCollection,
    train: float,
    val: float,
    test: float,
    seed=1667
) -> Tuple[ImageCollection, ImageCollection, ImageCollection]:

    rnd = random.Random(seed)

    trainset = {}
    valset = {}
    testset = {}

    for label in sorted(images.keys()):
        imagepaths = sorted(images[label])
        rnd.shuffle(imagepaths)

        w = train + val + test

        valstart = round((train * len(imagepaths)) / w)
        teststart = valstart + round((val * len(imagepaths)) / w)

        trainset[label] = imagepaths[0:valstart]
        valset[label] = imagepaths[valstart:teststart]
        testset[label] = imagepaths[teststart:]

        logging.info(
            "Label %s: train=%d val=%d test=%d",
            label,
            len(trainset[label]),
            len(valset[label]),
            len(testset[label])
        )

    return trainset, valset, testset


def prepare(args):
    trainset, valset, testset = split_collection(
        find_images(args["input"]),
        train=args["train"],
        val=args["val"],
        test=args["test"]
    )

    def copyall(fset, split, basepath):
        for label in fset:
            makedirs(os.path.join(basepath, split, label), exist_ok=True)

            for fpath in fset[label]:
                src = fpath
                srcname = os.path.basename(src)
                dst = os.path.join(basepath, split, label, srcname)

                print(f"Copy '{src}' to '{dst}'")
                copy(src, dst)

    makedirs(args["output"], exist_ok=False)

    copyall(trainset, "train", args["output"])
    copyall(valset, "val", args["output"])
    copyall(testset, "test", args["output"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    args = parser.parse_args()
    prepare(vars(args))
