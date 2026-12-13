"""Reading subject metadata from files."""
import yaml


def read_subject_yaml(file_path):
    """Read a subject file, as datasets in RT-COSMIK's layout provide them.

    Args:
        file_path: YAML file with ``id``, ``height`` (m), ``weight`` (kg) and
            ``gender`` keys.

    Returns:
        tuple: ``(id, height, weight, gender)``, None for a missing key.
    """
    with open(file_path, 'r') as f:
        data = yaml.safe_load(f)

    subject_id = data.get('id')
    height = data.get('height')
    weight = data.get('weight')
    gender = data.get('gender')

    return subject_id, height, weight, gender
