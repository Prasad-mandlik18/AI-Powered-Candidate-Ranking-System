import json

def flatten_candidate(candidate):
    """
    Convert a candidate dictionary into one text string.
    """

    text_parts = []

    for key, value in candidate.items():

        if isinstance(value, str):
            text_parts.append(value)

        elif isinstance(value, list):
            for item in value:
                text_parts.append(str(item))

        elif isinstance(value, dict):
            text_parts.append(json.dumps(value))

        elif value is not None:
            text_parts.append(str(value))

    return " ".join(text_parts)