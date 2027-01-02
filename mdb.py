"""Fetches one song of MDB Drums. mdb.py <number> <songs>. The makers' own split (MIREX 2017): training songs to choose on, test songs for the final score."""
import io,json,sys,urllib.request; from pathlib import Path; import soundfile as sf
AT='https://raw.githubusercontent.com/CarlSouthall/MDBDrums/b29e2d63c3a023506f4bf353c5b2e8a558eed135/MDB%20Drums/audio/full_mix/MusicDelta_'
G=dict(choose='80sRock BebopJazz Britpop CoolJazz Disco FunkJazz FusionJazz Reggae Rock Rockabilly Shadows Zeppelin'.split(),final='Beatles Country1 FreeJazz Gospel Grunge Hendrix LatinJazz ModalJazz Punk SpeedMetal SwingJazz'.split())
s=(G['choose']+G['final'])[int(sys.argv[1])]; O=Path(sys.argv[2]); (O/s).mkdir(parents=True); (O/'groups.json').write_text(json.dumps(G))
x,sr=sf.read(io.BytesIO(urllib.request.urlopen(AT+s+'_MIX.wav').read())); assert sr==44100; sf.write(O/s/'mix.flac',x,sr); print(s,x.shape)
