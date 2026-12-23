"""Create the source/evidence ZIP without weights, reports or runtime outputs."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def included(path, root):
    relative = path.relative_to(root)
    excluded = {'__pycache__', '.venv', '.git', '.ipynb_checkpoints', 'runs', 'artifacts', 'pretrained'}
    return (not any(part in excluded for part in relative.parts)
            and path.suffix not in {'.pyc', '.pt', '.pth', '.bin', '.safetensors', '.zip', '.pdf', '.tex', '.tmp'})


def main():
    root = Path(__file__).resolve().parents[1]
    destination = root.parent / 'assignment2_submission.zip'
    with ZipFile(destination, 'w', ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob('*')):
            if path.is_file() and included(path, root):
                archive.write(path, path.relative_to(root))
    print('Created:', destination)


if __name__ == '__main__':
    main()
