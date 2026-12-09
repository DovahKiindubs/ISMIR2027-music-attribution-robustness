"""Query identity must come from metadata when audio filenames are flat."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from music_attribution.data.identity import build_identity


class FlatQueryLayoutTest(unittest.TestCase):
    def test_flat_files_retain_metadata_membership(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            audio = root / 'audios'; audio.mkdir()
            structure = root / 'structure'; structure.mkdir()
            (audio / '001_v01.mp3').write_bytes(b'identity fixture, not decoded')
            (structure / '001_v01.json').write_text(json.dumps({'segments': []}))
            manifest = root / 'manifest.csv'
            row = dict(artist='reference artist', genre='test genre', genre_id='01_test',
                       version='1', song_id='track-id', dataset_file='001_v01.mp3',
                       source_title='source title', generated_title='generated title')
            with manifest.open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader(); writer.writerow(row)
            identity = build_identity(audio_root=audio, structure_root=structure,
                                      manifest_path=manifest, expected_tracks=1)[0].values
            self.assertEqual(identity['audio_relpath'], '001_v01.mp3')
            self.assertEqual(identity['structure_relpath'], '001_v01.json')
            self.assertEqual(identity['style_anchor'], row['artist'])
            self.assertEqual(identity['genre_id'], row['genre_id'])
            self.assertEqual(identity['source_title'], row['source_title'])
            self.assertEqual(identity['generated_title'], row['generated_title'])
            self.assertEqual(identity['prompt_id'], 'prompt_001')
