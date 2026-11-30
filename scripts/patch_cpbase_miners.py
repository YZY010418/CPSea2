#!/usr/bin/env python3
"""Apply integrity guards to legacy CPbase miners, retaining original backups.

Usage: python scripts/patch_cpbase_miners.py /path/to/legacy/miners
The source miners need not be tracked in this repository.
"""
import argparse
from pathlib import Path
import shutil


def patched(text, replacements):
    for old, new in replacements:
        if new in text:
            continue
        if text.count(old) != 1:
            raise ValueError(f'Expected exactly one patch location: {old!r}')
        text = text.replace(old, new, 1)
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    updates = {
        'find_cpbase_mp_AFDB.py': [
            ('import warnings\n', 'import warnings\nfrom cpbase_integrity import split_domain_id, validate_resid_header, RESIDUE_METADATA_HEADER\n'),
            ('RESIDUE_METADATA_HEADER = (\n    "Source_ID\\tCluster_ID\\tLigand_ID\\treceptor_res_ids\\tligand_res_ids\\n"\n)', '# Six-column header is defined in cpbase_integrity.'),
            ('        source_id = pdb_name[:-4]\n', '        source_id = pdb_name[:-4]\n        source_name, domain_id = split_domain_id(source_id)\n'),
            ('f"{source_id[:-2]}\\t"', 'f"{source_name}\\t{domain_id}\\t"'),
            ("    write_residue_header = not os.path.exists(residue_metadata_path)", "    validate_resid_header(residue_metadata_path)\n    write_residue_header = not os.path.exists(residue_metadata_path)"),
        ],
        'find_cpbase_PDB_0417.py': [
            ('middle_res_atoms.res_id[:] = middle_new_res_ids', 'middle_new_res_ids = middle_new_res_ids + 1  # ACE occupies residue 1\n            middle_res_atoms.res_id[:] = middle_new_res_ids'),
            ('import numpy as np\n', 'import numpy as np\nfrom cpbase_integrity import peptide_links\n'),
            ("            middle_res_atoms.ins_code[:] = ''\n\n            # reassign middle", "            # Preserve insertion codes until residue numbering is assigned.\n\n            # reassign middle"),
            ('            middle_res_atoms.res_id[:] = middle_new_res_ids\n', "            middle_res_atoms.res_id[:] = middle_new_res_ids\n            middle_res_atoms.ins_code[:] = ''\n"),

            ('    # Now we have the pieces that passed the first filter\n', '    cAA_peptide_links = peptide_links(atom_array_cAA)\n\n    # Now we have the pieces that passed the first filter\n'),
            ('            window_seq_pos = seq_pos[aa_idx_AA]\n', '            if not all(cAA_peptide_links[aa_idx_cAA[0]:aa_idx_cAA[-1]]):\n                continue\n            window_seq_pos = seq_pos[aa_idx_AA]\n'),
        ],
    }
    # Resolve all edits before changing any source file.
    prepared = [(args.directory/name, patched((args.directory/name).read_text(), replacements))
                for name, replacements in updates.items()]
    shutil.copyfile(Path(__file__).with_name('cpbase_integrity.py'), args.directory/'cpbase_integrity.py')
    for path, text in prepared:
        if text == path.read_text():
            continue
        backup = path.with_name(path.name + '.before_integrity_20261130')
        suffix = 1
        while backup.exists():
            backup = path.with_name(path.name + f'.before_integrity_20261130.{suffix}')
            suffix += 1
        with backup.open('x') as stream:
            stream.write(path.read_text())
        temporary = path.with_name(path.name + '.integrity.partial')
        with temporary.open('x') as stream:
            stream.write(text)
        temporary.replace(path)
        print(f'Patched {path}; backup: {backup}')

if __name__ == '__main__':
    main()
