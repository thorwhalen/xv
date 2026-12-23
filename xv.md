> built 2026-12-23 21:08 UTC from 0843a71 (main) · xv 0.1.5. Details: build_info.json

# index.html.md

# xv

Access to arxiv data: titles, abstracts and metadata for arxiv papers, as simple mappings backed by downloaded files.

```bash
pip install xv
```

# Examples

```python
from xv import *
```

## Raw store

At the point of writing this, my attempts enable `graze` to automatically confirm download in the googledrive downloads (which, when downloading too-big files, will tell the user it can’t scan the file and ask the user to confirm the download).

Therefore, the following files need to be downloaded manually:

* **titles**: https://drive.google.com/file/d/1Ul5mPePtoPKHZkH5Rm6dWKAO11dG98GN/view?usp=share_link
* **abstracts**: https://drive.google.com/file/d/1g3K-wlixFxklTSUQNZKpEgN4WNTFTPIZ/view?usp=share_link

(If those urls don’t work, perhaps they were updated: See here: https://alex.macrocosm.so/download .)

You can then copy them over to the place graze will look for by doing:

```python
from pathlib import Path
from xv.util import Graze
from xv.data_access import urls


g[urls['titles']] = Path('TITLES_DATA_LOCAL_FILEPATH').read_bytes()
g[urls['abstracts']] = Path('ABSTRACTS_DATA_LOCAL_FILEPATH').read_bytes()
```

```python
# from imbed.mdat.arxiv import urls
# from pathlib import Path

# g[urls['titles']] = Path('FILE_WHERE_YOU_DOWNLOADED_TITLES_DATA').read_bytes()
# g[urls['abstracts']] = Path('FILE_WHERE_YOU_DOWNLOADED_TITLES_DATA').read_bytes()

```

```python
from xv.util import Graze

g = Graze()
list(g)
```

```none
['https://drive.google.com/file/d/1Ul5mPePtoPKHZkH5Rm6dWKAO11dG98GN/view?usp=share_link',
 'https://drive.google.com/file/d/1g3K-wlixFxklTSUQNZKpEgN4WNTFTPIZ/view?usp=share_link',
 'https://arxiv.org/pdf/0704.0001']
```

```python
from xv import raw_sources

list(raw_sources)
```

```none
['titles', 'abstracts']
```

```python
raw = raw_sources['titles']
list(raw)
```

```none
['titles_7.parquet',
 'titles_23.parquet',
 'titles_15.parquet',
 'verifyResults.py',
 'titles_14.parquet',
 'titles_22.parquet',
 'titles_6.parquet',
 'titles_16.parquet',
 'titles_20.parquet',
 'titles_4.parquet',
 'titles_5.parquet',
 'titles_21.parquet',
 'params.txt',
 'titles_17.parquet',
 'exampleEmbed.py',
 'titles_12.parquet',
 'README.md',
 'titles_9.parquet',
 'titles_1.parquet',
 'titles_13.parquet',
 'titles_8.parquet',
 'titles_18.parquet',
 'titles_3.parquet',
 'titles_11.parquet',
 'titles_10.parquet',
 'titles_19.parquet',
 'titles_2.parquet']
```

```python
print(raw['exampleEmbed.py'].decode())
```

```none
from InstructorEmbedding import INSTRUCTOR

model = INSTRUCTOR('hkunlp/instructor-xl')
sentence = "3D ActionSLAM: wearable person tracking in multi-floor environments"
instruction = "Represent the Research Paper title for retrieval; Input:"
embeddings = model.encode([[instruction,sentence]])
print(embeddings)
```

```python
from InstructorEmbedding import INSTRUCTOR

model = INSTRUCTOR('hkunlp/instructor-xl')

```

```none
/Users/thorwhalen/.pyenv/versions/3.10.13/envs/p10/lib/python3.10/site-packages/InstructorEmbedding/instructor.py:7: TqdmExperimentalWarning: Using `tqdm.autonotebook.tqdm` in notebook mode. Use `tqdm.tqdm` instead to force console mode (e.g. in jupyter console)
  from tqdm.autonotebook import trange


load INSTRUCTOR_Transformer
max_seq_length  512
```

```python
sentence = "3D ActionSLAM: wearable person tracking in multi-floor environments"
instruction = "Represent the Research Paper title for retrieval; Input:"
embeddings = model.encode([[instruction, sentence]])

```

```python
print(raw['params.txt'].decode())
```

```none
prompt: Represent the Research Paper title for retrieval; Input:
type: title
time string: 20230518-185428
model: InstructorXL
version: 2.0
```

```python
print(raw['exampleEmbed.py'].decode())
```

```none
from InstructorEmbedding import INSTRUCTOR

model = INSTRUCTOR('hkunlp/instructor-xl')
sentence = "3D ActionSLAM: wearable person tracking in multi-floor environments"
instruction = "Represent the Research Paper title for retrieval; Input:"
embeddings = model.encode([[instruction,sentence]])
print(embeddings)
```

## The imbedding data store

And now, we’ll transform the raw store to get a convenient interface to the actual data of interest.

```python
b = raw['titles_1.parquet']
len(b)
```

```none
313383694
```

```python
from xv import sources  # raw store + wrapper. See parquet_codec code.

titles_tables = sources['titles']
abstract_tables = sources['abstracts']
print(list(titles_tables))
```

```none
[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
```

```python
titles_df = titles_tables[1]
titles_df
```

```none
.dataframe tbody tr th {
    vertical-align: top;
}

.dataframe thead th {
    text-align: right;
}
```

```python
abstract_df = abstract_tables[1]
abstract_df
```

```none
.dataframe tbody tr th {
    vertical-align: top;
}

.dataframe thead th {
    text-align: right;
}
```

```python
abstract_df['doi'].values
```

```none
array(['0704.0001', '0704.0002', '0704.0003', ..., '0812.3871',
       '0812.3872', '0812.3873'], dtype=object)
```

```python
from xv import arxiv_url

doi = abstract_df['doi'].values[0]
arxiv_url(doi)
```

```none
'https://arxiv.org/abs/0704.0001'
```

```python
from xv.data_access import resource_descriptions
resource_descriptions
```

```none
{'abs': 'Main page of article. Contains links to all other relevant information.',
 'pdf': 'Direct link to article pdf',
 'format': 'Page giving access to other formats',
 'src': 'Access to the original source files submitted by the authors.',
 'cits': 'Tracks citations of the article across various platforms and databases.',
 'html': 'Link to the ar5iv html page for the article.'}
```

```python
doi = '0704.0001'

for resource, description in resource_descriptions.items():
    print(f"{resource}: {description}")
    print(f"Example: {arxiv_url(doi, resource)}")
    print("")

```

```none
abs: Main page of article. Contains links to all other relevant information.
Example: https://arxiv.org/abs/0704.0001

pdf: Direct link to article pdf
Example: https://arxiv.org/pdf/0704.0001

format: Page giving access to other formats
Example: https://arxiv.org/format/0704.0001

src: Access to the original source files submitted by the authors.
Example: https://arxiv.org/src/0704.0001

cits: Tracks citations of the article across various platforms and databases.
Example: https://arxiv.org/cits/0704.0001

html: Link to the ar5iv html page for the article.
Example: https://ar5iv.labs.arxiv.org/html/0704.0001
```

```python
arxiv_url(doi, 'pdf')
```

```none
'https://arxiv.org/pdf/0704.0001'
```

```python
pdf_bytes = g[arxiv_url(doi, 'pdf')]
```

```none
The contents  (~1.647MB) of https://arxiv.org/pdf/0704.0001 are being downloaded...
```

```python
abstract_df.embeddings.values[0].shape
```

```none
(768,)
```


# api.html.md

# API reference

| [`xv`](_autosummary/xv.html.md#module-xv)   | Access to arxiv resources   |
|-----------------------------------------------------------------|-----------------------------|


# _autosummary/xv.html.md

# xv

Access to arxiv resources

```pycon
>>> from xv import raw_sources
>>> list(raw_sources)
['titles', 'abstracts']
>>> from xv import sources  # raw store + wrapper. See parquet_codec code.
>>> titles_tables = sources['titles']
abstract_tables = sources['abstracts']
>>> print(list(titles_tables))
[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
>>> titles_df = titles_tables[1]
```

etc.

### Modules

| [`data_access`](_autosummary/xv.data_access.html.md#module-xv.data_access)   | Accessing and preparing arxiv data for the xv project.   |
|--------------------------------------------------------------------------------------|----------------------------------------------------------|
| [`util`](_autosummary/xv.util.html.md#module-xv.util)                 | Utils                                                    |


# _autosummary/xv.data_access.html.md

# xv.data_access

Accessing and preparing arxiv data for the xv project.

The data was found at [https://alex.macrocosm.so/download](https://alex.macrocosm.so/download)

At the point of writing this, my attempts enable `graze` to automatically confirm
download in the googledrive downloads (which, when downloading too-big files,
will tell the user it can’t scan the file and ask the user to confirm the download).

Therefore, the following files need to be downloaded manually:

* **titles**: [https://drive.google.com/file/d/1Ul5mPePtoPKHZkH5Rm6dWKAO11dG98GN/view?usp=share_link](https://drive.google.com/file/d/1Ul5mPePtoPKHZkH5Rm6dWKAO11dG98GN/view?usp=share_link)
* **abstracts**: [https://drive.google.com/file/d/1g3K-wlixFxklTSUQNZKpEgN4WNTFTPIZ/view?usp=share_link](https://drive.google.com/file/d/1g3K-wlixFxklTSUQNZKpEgN4WNTFTPIZ/view?usp=share_link)

(If those urls don’t work, perhaps they were updated: See here: [https://alex.macrocosm.so/download](https://alex.macrocosm.so/download) .)

You can then copy them over to the place graze will look for by doing:

```python
from pathlib import Path
from imbed.util import Graze
from imbed.mdat.arxiv import urls

g[urls['titles']] = Path('TITLES_DATA_LOCAL_FILEPATH').read_bytes()
g[urls['abstracts']] = Path('ABSTRACTS_DATA_LOCAL_FILEPATH').read_bytes()
```

### Functions

| [`arxiv_url`](_autosummary/xv.data_access.html.md#xv.data_access.arxiv_url)(uri[, resource, if_unparsable])   | Return the URL for the given URI translated to the specified resource.                                    |
|----------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------|
| `compile_arxiv_uri`(data)                                                                    |                                                                                                           |
| [`extract_arxiv_doi`](_autosummary/xv.data_access.html.md#xv.data_access.extract_arxiv_doi)(s)                        | Extracts and returns a valid arXiv-assigned DOI from the input string if present, otherwise returns None. |
| [`extract_doi`](_autosummary/xv.data_access.html.md#xv.data_access.extract_doi)(s)                              | Extracts and returns a valid DOI from the input string if present, otherwise returns None.                |
| `parse_arxiv_uri`(uri)                                                                       |                                                                                                           |
| `return_input`(x)                                                                            |                                                                                                           |
| `return_none`(x)                                                                             |                                                                                                           |

### xv.data_access.arxiv_url(uri, resource='abs', \*, if_unparsable=<function return_input>)

Return the URL for the given URI translated to the specified resource.

* **Parameters:**
  * **uri** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The URI to be parsed: an arXiv identifier (0704.0001, arXiv:0704.0001, or 10.48550/arXiv.0704.0001),
    https://arxiv.org/{resource}/{doi}, or https://ar5iv.labs.arxiv.org/html/{doi}
  * **resource** ([`Literal`](https://docs.python.org/3/library/typing.html#typing.Literal)[`'abs'`, `'pdf'`, `'format'`, `'src'`, `'cits'`, `'html'`]) – The desired resource type.
  * **if_unparsable** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Function to call if the URI cannot be parsed.
    If None, it will raise a ValueError.
* **Returns:**
  The compiled URL for the specified resource.
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

```pycon
>>> arxiv_url('0704.0001')
'https://arxiv.org/abs/0704.0001'
>>> arxiv_url('https://arxiv.org/abs/10.3233', 'pdf')
'https://arxiv.org/pdf/10.3233'
>>> arxiv_url('https://arxiv.org/abs/10.3233', 'html')
'https://ar5iv.labs.arxiv.org/html/10.3233'
>>> arxiv_url('10.3233', 'abs')
'10.3233'
```

### xv.data_access.extract_arxiv_doi(s)

Extracts and returns a valid arXiv-assigned DOI from the input string if present,
otherwise returns None. Supports DOIs of the form:

> - “10.48550/arXiv.2202.01037”
> - “doi:10.48550/arXiv.2202.01037”
> - “doi://10.48550/arXiv.2202.01037”

The DOI always uses the prefix 10.48550 and the base arXiv identifier (no version).

```pycon
>>> extract_arxiv_doi("10.48550/arXiv.2505.07987")
'10.48550/arXiv.2505.07987'
>>> extract_arxiv_doi("doi:10.48550/arXiv.2302.11894")
'10.48550/arXiv.2302.11894'
>>> extract_arxiv_doi("doi://10.48550/arXiv.1234.56789")
'10.48550/arXiv.1234.56789'
>>> extract_arxiv_doi("10.48550/arXiv.2202.01037v2") is None
True
>>> extract_arxiv_doi("arXiv:2202.01037") is None
True
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)

### xv.data_access.extract_doi(s)

Extracts and returns a valid DOI from the input string if present,
otherwise returns None. Supports strings of the form:

> - “10.1234/abcd”
> - “doi:10.1234/abcd”
> - “doi://10.1234/abcd”
* **Parameters:**
  **s** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Input string potentially containing a DOI.
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)
* **Returns:**
  The DOI without any protocol prefix, or None if not a valid DOI.

```pycon
>>> extract_doi("10.1000/182")
'10.1000/182'
>>> extract_doi("doi:10.1234/ABC-123")
'10.1234/ABC-123'
>>> extract_doi("random string") is None
True
```


# _autosummary/xv.util.html.md

# xv.util

Utils

### Functions

| `get_xv_app_folder`(name, \*[, ensure_exists])   |    |
|--------------------------------------------------|----|


# about-this-build.html.md

# About this build

This documentation was built on **2026-12-23 21:08 UTC** from commit 0843a71 on branch main, for **xv 0.1.5** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 0843a71dfae1f79902d1bf80a901337bf95c576b |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/xv         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/xv                                                                 |
| Run          | 51438128973                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 0843a71dfae1f79902d1bf80a901337bf95c576b (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                             |
|---------------|-----------------------------|
| theme         | auto (Sphinx theme shibuya) |
| accent        | #92371b                     |
| api_generator | autosummary                 |
| ignore        | tests/, scrap/, examples/   |
| agent_outputs | true                        |
| aggregates    | md                          |
| ai_artifacts  | true                        |

## Package on PyPI

Latest release: 0.1.5, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/thorwhalen/xv && cd xv
git checkout 0843a71dfae1f79902d1bf80a901337bf95c576b
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).


