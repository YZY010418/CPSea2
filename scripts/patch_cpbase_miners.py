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
    optional_updates = {
        'RescueCPbasePDB_Structure.py': [
            ('import argparse\n', 'import argparse\nfrom cpbase_integrity import replace_whitespace_field\nfrom audit_pdb_release import prepare_rescue_text\n'),
            ('row_line = row_line.replace(old_token, new_token, 1)',
             'row_line = replace_whitespace_field(row_line, ligand_col, new_token)'),
            ('    cleaned_text = "".join(cleaned_lines)\n',
             '    cleaned_text = prepare_rescue_text("".join(cleaned_lines))\n'),
        ],
        'check_ligand_amide_breaks.py': [
            ('DEFAULT_EXCLUDE_COMPS = {b"ACE", b"NME", b"NH2", b"FOR", b"HOH", b"WAT"}',
             'DEFAULT_EXCLUDE_COMPS = {b"HOH", b"WAT"}'),
            ('    if G_STANDARD_ONLY:\n        return comp_b in AA3',
             '    if comp_b in {b"ACE", b"NME", b"NH2", b"FOR"}:\n        return True\n    if G_STANDARD_ONLY:\n        return comp_b in AA3'),
            ('except caps/waters.', 'except waters, including terminal caps.'),
            ('        if dist > G_MAX_DIST:',
             '        if not math.isfinite(dist) or not 0.8 <= dist <= G_MAX_DIST:'),
            ('"reason": "too_long",', '"reason": "invalid_C_N_distance",'),
            ('default checks all non-cap L-chain residues with N/C atoms',
             'terminal caps are always checked; default also checks nonstandard L-chain residues with N/C atoms'),
        ],
    }
    updates.update({name: edits for name, edits in optional_updates.items()
                    if (args.directory/name).exists()})
    # Resolve all edits before changing any source file.
    prepared = [(args.directory/name, patched((args.directory/name).read_text(), replacements))
                for name, replacements in updates.items()]
    shutil.copyfile(Path(__file__).with_name('cpbase_integrity.py'), args.directory/'cpbase_integrity.py')
    if 'RescueCPbasePDB_Structure.py' in updates:
        shutil.copyfile(Path(__file__).with_name('audit_pdb_release.py'), args.directory/'audit_pdb_release.py')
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
