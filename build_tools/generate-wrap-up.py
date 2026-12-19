import argparse
import glob
import json
import os


def extract_python_code_blocks(md_file_path):
    """
    Extract Python code blocks from a markdown file.

    Args:
        md_file_path (str): Path to the markdown file

    Returns:
        list: List of extracted Python code blocks
    """
    code_blocks = []
    in_python_block = False
    current_block = []

    with open(md_file_path, "r", encoding="utf-8") as file:
        for line in file:
            line = line.rstrip("\n")

            if line.strip() == "```python":
                in_python_block = True
                current_block = []
            elif line.strip() == "```" and in_python_block:
                in_python_block = False
                code_blocks.append("\n".join(current_block))
            elif in_python_block:
                current_block.append(line)

    return code_blocks


def write_jupyter_notebook_file(
    code_blocks, output_file="notebook_from_md.py"
):
    """
    Writes extracted code blocks to a Python file formatted as Jupyter notebook cells.

    Args:
        code_blocks (list): List of code blocks to write
        output_file (str): Path to the output file
    """
    with open(output_file, "w", encoding="utf-8") as file:
        file.write(
            "# %% [markdown] \n # ## Notebook generated from Markdown file\n\n"
        )

        for i, block in enumerate(code_blocks, 1):
            file.write(f"# %% [markdown]\n# ## Cell {i}\n\n# %%\n{block}\n\n")

        print(
            f"Successfully wrote {len(code_blocks)} code cells to"
            f" {output_file}"
        )


def write_ipynb_file(code_blocks, output_file="notebook_from_md.ipynb"):
    """
    Write extracted code blocks to a Jupyter .ipynb notebook file.

    Args:
        code_blocks (list): List of Python code block strings to write as cells
        output_file (str): Path to the output .ipynb file
    """
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["## Notebook generated from Markdown file"],
        }
    ]
    for i, block in enumerate(code_blocks, 1):
        cells.append(
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [f"## Cell {i}"],
            }
        )
        cells.append(
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [line + "\n" for line in block.splitlines()],
            }
        )

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(notebook, file, indent=1)
        file.write("\n")

    print(f"Successfully wrote {len(code_blocks)} code cells to {output_file}")


def process_quiz_files(input_path, output_dir, output_format="py"):
    """
    Process all wrap_up_quiz files in the input path and convert them to notebooks.

    Args:
        input_path (str): Path to look for wrap_up_quiz files in subfolders
        output_dir (str): Directory to write the generated notebooks
        output_format (str): Output format, either "py" or "ipynb"
    """
    # Create output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")

    # Find all files containing "wrap_up_quiz" in their name in the input path subfolders
    quiz_files = sorted(
        glob.glob(f"{input_path}/**/*wrap_up_quiz*.md", recursive=True)
    )

    if not quiz_files:
        print(f"No wrap_up_quiz.md files found in {input_path} subfolders.")
        return

    print(f"Found {len(quiz_files)} wrap_up_quiz files to process.")

    # Process each file
    for md_file_path in quiz_files:
        print(f"\nProcessing: {md_file_path}")

        # Extract code blocks
        code_blocks = extract_python_code_blocks(md_file_path)

        # Generate output filename
        subfolder = os.path.basename(os.path.dirname(md_file_path))
        ext = "ipynb" if output_format == "ipynb" else "py"
        output_file = os.path.join(
            output_dir, f"{subfolder}_wrap_up_quiz.{ext}"
        )

        # Display results and write notebook file
        if code_blocks:
            print(f"Found {len(code_blocks)} Python code blocks")
            if output_format == "ipynb":
                write_ipynb_file(code_blocks, output_file=output_file)
            else:
                write_jupyter_notebook_file(
                    code_blocks, output_file=output_file
                )
        else:
            print(f"No Python code blocks found in {md_file_path}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract Python code blocks from wrap-up quiz markdown files."
    )
    parser.add_argument(
        "input_path", help="Directory containing wrap-up quiz markdown files."
    )
    parser.add_argument(
        "output_dir", help="Directory to write generated files."
    )
    parser.add_argument(
        "--format",
        choices=("py", "ipynb"),
        default="py",
        help="Output file format (default: py).",
    )
    args = parser.parse_args()
    process_quiz_files(
        args.input_path, args.output_dir, output_format=args.format
    )
