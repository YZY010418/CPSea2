import importlib.util
from pathlib import Path
import sys
import shutil
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cpbase_integrity import split_domain_id, validate_resid_header, RESIDUE_METADATA_HEADER, peptide_links, replace_whitespace_field
from repair_afdb_resid import apply


class IntegrityTests(unittest.TestCase):
    def test_ligand_id_replacement_cannot_change_residue_ids(self):
        row = 'A  14 . R 4 4\n'
        self.assertEqual(replace_whitespace_field(row, 5, '1'), 'A  14 . R 4 1\n')
        self.assertEqual(replace_whitespace_field('A 11 . R 1 11,12\n', 5, '1,2'),
                         'A 11 . R 1 1,2\n')

    def test_complete_domain_suffix(self):
        for domain in (0, 1, 9, 10, 11, 12, 100):
            self.assertEqual(split_domain_id(f'AF-X-F1_{domain}'), ('AF-X-F1', str(domain)))
        for invalid in ('AF-X-F1', 'AF-X-F1_', 'AF-X-F1_x', '_10'):
            with self.assertRaises(ValueError):
                split_domain_id(invalid)

    def test_no_append_to_legacy_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'map.tsv'
            validate_resid_header(path)
            path.write_text('Source_ID\tCluster_ID\tLigand_ID\treceptor_res_ids\tligand_res_ids\n')
            with self.assertRaises(ValueError): validate_resid_header(path)
            path.write_text(RESIDUE_METADATA_HEADER)
            validate_resid_header(path)

    def test_physical_links_including_caps_and_numbering_gaps(self):
        atoms = SimpleNamespace(chain_id=['A']*6,res_id=[1,1,10,10,11,11],
                                ins_code=['']*6,atom_name=['N','C']*3,
                                coord=[(0,0,0),(1,0,0),(2.3,0,0),(3.3,0,0),(4.6,0,0),(5.6,0,0)])
        self.assertEqual(peptide_links(atoms),[True,True])
        atoms.coord[4]=(20,0,0)
        self.assertEqual(peptide_links(atoms),[True,False])
        atoms.coord[2]=(float('nan'),0,0)
        self.assertEqual(peptide_links(atoms),[False,False])
        atoms.chain_id[2:]=['B']*4
        self.assertFalse(peptide_links(atoms)[0])

    @unittest.skipUnless(shutil.which('pigz'), 'pigz required for streaming gzip repair')
    def test_streaming_gzip_repair(self):
        import gzip
        from repair_afdb_resid import apply_gzip
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'map.tsv'
            old = 'AF-X-F1_\tNA\t1\t2\t1-3\t5-9'
            new = old.replace('AF-X-F1_\tNA', 'AF-X-F1\t11')
            original = ('header\n' + old + '\nunchanged\n').encode()
            with gzip.open(str(source) + '.gz', 'wb') as stream:
                stream.write(original)
            result = apply_gzip([{'file':str(source), 'line':2, 'old':old, 'new':new}], root/'fixed', 2)
            with gzip.open(result[0]['output'], 'rb') as stream:
                self.assertEqual(stream.read(), original.replace(old.encode(),new.encode()))
            self.assertTrue(result[0]['verified'])

    def test_repair_preserves_all_other_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); source=root/'old.tsv'
            old='AF-X-F1_\tNA\t3\t2\t1-5\t8-12'
            new='AF-X-F1\t11\t3\t2\t1-5\t8-12'
            original=RESIDUE_METADATA_HEADER+old+'\nAF-Y-F1\t0\t0\t1\t1-3\t8-12\n'
            source.write_text(original)
            summary=apply([{'file':str(source),'line':2,'old':old,'new':new}],root/'fixed')
            self.assertTrue(summary[0]['verified'])
            self.assertEqual(source.read_text(),original)
            self.assertEqual((root/'fixed'/'old.tsv').read_text(),original.replace(old,new))


@unittest.skipUnless(importlib.util.find_spec('gemmi'), 'gemmi required for CIF tests')
class CifTests(unittest.TestCase):
    def test_normalization_updates_bonds_without_changing_coordinates(self):
        import gemmi
        from audit_pdb_release import normalize_ligand_numbering
        doc=gemmi.cif.Document(); b=doc.add_new_block('X_cluster0_ligand1')
        b.set_mmcif_category('_atom_site.',{
            'label_asym_id':['L']*5,'label_seq_id':['1','1','1','2','3'],
            'auth_seq_id':['1','1','1','2','3'],'label_comp_id':['ACE','ALA','ALA','GLY','NME'],
            'label_atom_id':['C','N','C','C','N'],'Cartn_x':['0','1.3','2.3','3.3','4.6'],
            'Cartn_y':['0']*5,'Cartn_z':['0']*5},raw=True)
        b.set_mmcif_category('_struct_conn.',{
            'ptnr1_label_asym_id':['L'],'ptnr2_label_asym_id':['L'],
            'ptnr1_label_seq_id':['1'],'ptnr2_label_seq_id':['1'],
            'ptnr1_label_comp_id':['ACE'],'ptnr2_label_comp_id':['ALA']},raw=True)
        coords=list(b.find_values('_atom_site.Cartn_x'))
        self.assertEqual(normalize_ligand_numbering(doc),1)
        self.assertEqual(list(b.find_values('_atom_site.label_seq_id')),['1','2','2','3','4'])
        self.assertEqual(list(b.find_values('_struct_conn.ptnr2_label_seq_id')),['2'])
        self.assertEqual(list(b.find_values('_atom_site.Cartn_x')),coords)
        self.assertEqual(normalize_ligand_numbering(doc),0)


@unittest.skipUnless(importlib.util.find_spec('gemmi'), 'gemmi required for CIF tests')
class ReleaseRegressionTests(unittest.TestCase):
    def test_backup_repair_preserves_auth_ids_and_removes_orphans(self):
        import gemmi
        from audit_pdb_release import expected_from_backup, map_rows, atoms
        doc = gemmi.cif.Document()
        b = doc.add_new_block('X_cluster3_receptor')
        b.set_mmcif_category('_atom_site.', {
            'label_asym_id':['R','R'], 'label_seq_id':['1','2'],
            'label_comp_id':['ALA','GLY'], 'label_atom_id':['CA','CA'],
            'Cartn_x':['0','1'], 'Cartn_y':['0','0'], 'Cartn_z':['0','0']}, raw=True)
        b.set_mmcif_category('_cpsea_receptor_ligand_map.', {
            'auth_asym_id':['A','A'], 'auth_seq_id':['14','44'],
            'pdbx_PDB_ins_code':['.','.'], 'label_asym_id':['R','R'],
            'label_seq_id':['1','2'], 'ligand_ids':['4','1']}, raw=True)
        doc.add_new_block('X_cluster3_ligand1')
        doc.add_new_block('X_cluster3_ligand4')
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'backup.cif'
            doc.write_file(str(path))
            fixed=expected_from_backup(path,'X_cluster2',{1})
        receptor=fixed['X_cluster2_receptor']
        self.assertEqual(map_rows(receptor)[0]['auth_seq_id'],'14')
        self.assertEqual(map_rows(receptor)[0]['ligand_ids'],'1')
        self.assertEqual(len(map_rows(receptor)),1)
        self.assertEqual(len(atoms(receptor)),1)
        self.assertEqual([b.name for b in fixed],['X_cluster2_receptor','X_cluster2_ligand1'])

    def test_remove_broken_cap_keeps_other_sample_ids(self):
        import gemmi
        from audit_pdb_release import map_rows
        from finalize_pdb_release import remove_ligands
        doc=gemmi.cif.Document()
        b=doc.add_new_block('X_cluster0_receptor')
        b.set_mmcif_category('_atom_site.', {
            'label_asym_id':['R','R'], 'label_seq_id':['1','2'],
            'label_comp_id':['ALA','GLY'], 'label_atom_id':['CA','CA'],
            'Cartn_x':['0','1'], 'Cartn_y':['0','0'], 'Cartn_z':['0','0']},raw=True)
        b.set_mmcif_category('_cpsea_receptor_ligand_map.',{
            'label_asym_id':['R','R'],'label_seq_id':['1','2'],'ligand_ids':['1,2','1']},raw=True)
        doc.add_new_block('X_cluster0_ligand1')
        doc.add_new_block('X_cluster0_ligand2')
        self.assertTrue(remove_ligands(doc,{'X_cluster0_ligand1'}))
        self.assertEqual([b.name for b in doc],['X_cluster0_receptor','X_cluster0_ligand2'])
        self.assertEqual(map_rows(doc[0]),[{'label_asym_id':'R','label_seq_id':'1','ligand_ids':'2'}])

if __name__ == '__main__':
    unittest.main()
