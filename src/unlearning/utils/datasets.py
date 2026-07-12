from pathlib import Path
from unlearning.utils.config import DATA_DIR

HF_DATASET_SUFFIXES = [
    ".csv",
    ".tsv",
    ".json",
    ".jsonl",
    ".txt",
    ".parquet",
    ".arrow",
    ".xml",
    ".csv.gz",
    ".csv.bz2",
    ".csv.xz",
    ".csv.zst",
    ".json.gz",
    ".jsonl.gz",
    ".parquet.gz",
]

# TODO only works for wikitext case

def find_file(folder_path, required_folder, name_contains, extensions):
    """
    Traverse:
        folder_path/
            required_folder/
                <only subfolder>/
                    <only subfolder>/
                        target files

    Parameters
    ----------
    folder_path : str or Path
        Starting directory.
    required_folder : str
        Name of the required first-level subfolder.
    name_contains : str
        Substring that must appear in the filename (case-insensitive).
    extensions : iterable[str]
        Allowed file extensions, e.g. [".json", ".csv"].

    Returns
    -------
    Path
        The matching file.

    Raises
    ------
    NotADirectoryError
    FileNotFoundError
    RuntimeError
    """
    root = Path(folder_path)

    if not root.is_dir():
        raise NotADirectoryError(f"'{root}' is not a valid directory.")

    # Normalize extensions
    extensions = {ext.lower() if ext.startswith(".") else "." + ext.lower()
                  for ext in extensions}

    # Level 1
    current = root / required_folder
    if not current.is_dir():
        raise FileNotFoundError(
            f"Expected subfolder '{required_folder}' in '{root}'."
        )

    # Level 2
    subfolders = [p for p in current.iterdir() if p.is_dir()]
    if len(subfolders) != 1:
        raise RuntimeError(
            f"Expected exactly one subfolder inside '{current}', found {len(subfolders)}."
        )
    current = subfolders[0]

    # Level 3
    subfolders = [p for p in current.iterdir() if p.is_dir()]
    if len(subfolders) != 1:
        raise RuntimeError(
            f"Expected exactly one subfolder inside '{current}', found {len(subfolders)}."
        )
    current = subfolders[0]

    # Find matching files
    matching = [
        p for p in current.iterdir()
        if (
            p.is_file()
            and p.suffix.lower() in extensions
            and name_contains.lower() in p.name.lower()
        )
    ]

    if not matching:
        raise FileNotFoundError(
            f"No {sorted(extensions)} file containing '{name_contains}' found in '{current}'."
        )

    if len(matching) > 1:
        raise RuntimeError(
            f"Expected exactly one matching file in '{current}', found {len(matching)}."
        )

    return matching[0]


def resolve_dataset(dataset_path: str, **kwargs):
    p = Path(dataset_path).resolve()

    # Check if it's valid path or name
    if not p.exists():
        p = DATA_DIR / dataset_path
        if not p.exists():
            raise ValueError(
                    f"{dataset_path} is not a valid dataset folder nor an existing dataset in the {DATA_DIR.name} folder"
                )

    # HF snapshot directory:
    # dataset/snapshots/hash
    if p.parent.name == "snapshots":
        dataset_dir = p
        dataset_name = p.parent.parent.name
    elif p.parent.parent.name == "snapshots":
        dataset_dir = p
        dataset_name = p.parent.parent.parent.name

    # dataset directory containing snapshots/
    elif (p / "snapshots").exists():
        snapshots = list((p / "snapshots").iterdir())
        if len(snapshots) != 1:
            raise ValueError(
                f"Expected exactly one snapshot in {p/'snapshots'}"
            )
        if kwargs.get("split", False): # False if not provided
            split = kwargs.get("split", False)
        else :
            split = "test"
        dataset_dir = find_file(p, "snapshots", split, HF_DATASET_SUFFIXES)
        dataset_name = p.name

    # Normal directory containing config.json
    else:
        dataset_dir = p
        dataset_name = p.name
    

    # Clean HF cache names
    if dataset_name.startswith("datasets--"):
        dataset_name = dataset_name.replace("datasets--", "")
        dataset_name = dataset_name.split("--")[-1]

    return dataset_name, str(dataset_dir)
