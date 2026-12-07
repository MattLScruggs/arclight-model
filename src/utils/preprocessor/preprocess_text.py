import zipfile
import re
import json
from pathlib import Path
import pandas as pd
from datasets import load_dataset, DatasetDict, load_from_disk
import os
import shutil
import xml.etree.ElementTree as ElementTree
from bs4 import BeautifulSoup


#######
## Removes boilerplate text from EPUB files and builds a JSONL dataset for tokenizer training.
#######


def clean_epub_boilerplate(epub_path):
    extracted_text = []

    # Define keywords for whole files we want to completely skip
    banned_file_keywords = ['copyright', 'toc', 'contents', 'titlepage', 'index', 'bib', 'auth', 'cover', 'nav']

    with zipfile.ZipFile(epub_path, 'r') as archive:
        # Step 1: Find the manifest configuration file (.opf)
        opf_path = None
        for file_name in archive.namelist():
            if file_name.endswith('.opf'):
                opf_path = file_name
                break

        if not opf_path:
            return ""

        # Step 2: Parse the XML manifest to find the reading order (spine)
        opf_content = archive.read(opf_path)
        root = ElementTree.fromstring(opf_content)

        manifest_items = {}
        for item in root.findall('.//{*}item'):
            manifest_items[item.attrib.get('id')] = item.attrib.get('href')

        # Step 3: Iterate through the spine in the actual reading order
        spine_items = root.findall('.//{*}itemref')

        for itemref in spine_items:
            idref = itemref.attrib.get('idref')
            file_href = manifest_items.get(idref)

            if not file_href:
                continue

            # Perform Macro-Filtering: Skip files that match our boilerplate keywords
            if any(keyword in file_href.lower() for keyword in banned_file_keywords):
                continue

            actual_path = None
            for name in archive.namelist():
                if name.endswith(file_href):
                    actual_path = name
                    break

            if not actual_path:
                continue

            # Step 4: Extract and clean the XHTML content of valid chapters
            html_content = archive.read(actual_path)
            soup = BeautifulSoup(html_content, 'html.parser')

            # Micro-Filtering: Strip out semantic HTML noise containers
            for noisy_element in soup(['header', 'footer', 'nav', 'script', 'style']):
                noisy_element.decompose()

            # Extract the raw structural text
            chapter_text = soup.get_text(separator=' ')

            # Step 5: Heuristic Regex Filter for remaining inline legal boilerplate
            clean_lines = []
            for line in chapter_text.split('\n'):
                line_strip = line.strip()
                if re.search(r'(all rights reserved|printed in|isbn\s*[:-]?|copyright\s*©)', line_strip, re.IGNORECASE):
                    continue
                if line_strip:
                    clean_lines.append(line_strip)

            extracted_text.append('\n'.join(clean_lines))

    return '\n\n'.join(extracted_text)

######
## Builds a JSONL dataset from a list of EPUB files, applying the cleaning function above
######

def build_jsonl_dataset(epub_file_list, output_jsonl_path):
    """Processes a list of EPUB paths and streams them to a JSONL file."""
    with open(output_jsonl_path, 'w', encoding='utf-8') as out_file:
        for epub_file in epub_file_list:
            clean_text = clean_epub_boilerplate(epub_file)

            if clean_text:
                words = re.findall(r'\w+', clean_text)
                # Package as a self-contained JSON object
                record = {
                    "source": epub_file,
                    "text": clean_text,
                    "word_count": len(words)
                }
                out_file.write(json.dumps(record, ensure_ascii=False) + '\n')



def load_hf_dataset_to_disk(dataset_name, output_dir):
    """Loads a Hugging Face dataset and saves it to disk in JSONL format."""
    dataset = load_dataset(dataset_name)
    for split, split_dataset in dataset.items():
        split_dataset.to_json(f"{output_dir}/output-{split}.jsonl")

print("Dataset saved as JSONL files.")



