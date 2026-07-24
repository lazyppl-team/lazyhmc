def dict_to_sorted_string(params: dict) -> str:
    return "_".join(f"{k}{params[k]}" for k in sorted(params)) + "_"
