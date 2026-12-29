"""Prepare a dynamic-spatial, opset-13 YuNet model or an FP16 variant."""
import argparse
from pathlib import Path
import onnx
from onnx import version_converter

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["dynamic", "fp16"])
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("input and output must be different files")
    model = onnx.load(str(args.input))
    if args.mode == "dynamic":
        shape = model.graph.input[0].type.tensor_type.shape.dim
        if len(shape) != 4 or shape[1].dim_value != 3:
            raise ValueError("Expected NCHW input with three channels")
        shape[2].dim_param = "height"
        shape[3].dim_param = "width"
        for output in model.graph.output:
            dims = output.type.tensor_type.shape.dim
            if len(dims) == 3:
                dims[1].dim_param = "cells_" + output.name.rsplit("_", 1)[-1]
        del model.graph.value_info[:]
        model = version_converter.convert_version(model, 13)
    else:
        from onnxconverter_common import float16
        model = float16.convert_float_to_float16(model, keep_io_types=True)
    onnx.checker.check_model(model)
    onnx.save(model, str(args.output))
    print(f"Saved {args.output}")

if __name__ == "__main__":
    main()
