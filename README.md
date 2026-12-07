# arclight-model
Development repo for Arclight model v0.1

## Install for development

From the repository root, install the project into the selected Python environment:

```powershell
python -m pip install -e .
```

The editable install makes the packages under `src` importable without setting
`PYTHONPATH`. For example:

```python
from model import BPETokenizerSimple
from model.BPETokenizer import BPETokenizerSimple
```
