## Edited files

- .github/workflows delete all KEEP ours: main.yml and tag.yaml
- README.md
- .pre-commit-config.yaml
- wur_tests/

## Important
in original comment# /tests/dataset/formats/test_coco.py/test_load_coco_annotations_rejects_unsafe_file_name 

## Merging
It is clever to not merge tests/ because then older/newer files will be overwritten



## to validate result
```bash
pytest wur_test/
pytest tests/
```