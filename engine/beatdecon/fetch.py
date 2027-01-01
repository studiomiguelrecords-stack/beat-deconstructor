"""Links. YouTube and SoundCloud through yt-dlp. A Spotify link only gives the song's name: its sound is protected and is left alone."""
import html, json, os, re, shutil, subprocess, tempfile, urllib.request
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from .audio import NOWIN, Problem, run, tool

LONGEST = 15 * 60


def kind(text):
    """'file', 'spotify', 'media' or raises."""
    if os.path.isfile(text):
        return 'file'
    p = urlsplit(text.strip()); host = (p.hostname or '').lower()
    if p.scheme not in ('http', 'https') or not host:
        raise Problem('Paste a YouTube, SoundCloud or Spotify link, or choose a file.')
    is_ = lambda *names: any(host == n or host.endswith('.' + n) for n in names)
    if is_('spotify.com', 'spotify.link'):
        return 'spotify'
    if is_('youtube.com', 'youtu.be', 'soundcloud.com', 'freesound.org'):
        return 'media'
    raise Problem('This link is not from YouTube, SoundCloud or Spotify.')


def _common():
    return [tool('yt-dlp'), '--ignore-config', '--no-playlist', '--no-warnings', '--encoding', 'utf-8',
            '--ffmpeg-location', os.path.dirname(tool('ffmpeg'))]


def _reason(b):
    lines = [l for l in b.decode('utf8', 'replace').strip().splitlines() if l.startswith('ERROR')]
    t = re.sub(r'^ERROR:\s*(\[[^\]]*\]\s*)?', '', lines[-1])[:200] if lines else 'The page did not answer.'
    return t.rstrip('. ') + '. If this keeps happening, run Setup.cmd again: it updates yt-dlp.'


def _page(url):
    q = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(q, timeout=20) as r:
        return r.read(3_000_000).decode('utf8', 'replace')


def spotify_name(link):
    """'Artist - Title' from the public page."""
    p = urlsplit(link.strip())
    try:
        page = _page(urlunsplit((p.scheme, p.netloc, p.path, '', '')))
    except OSError:
        raise Problem('Spotify did not answer. Paste the YouTube or SoundCloud link instead.')
    def meta(name):
        m = re.search(r'<meta[^>]+(?:property|name)="%s"[^>]+content="([^"]*)"' % re.escape(name), page)
        return html.unescape(m[1]).strip() if m else ''
    title, about = meta('og:title'), meta('og:description')
    if not title or '/track/' not in link and 'spotify.link' not in link:
        raise Problem('Use the link of one Spotify song, not of an album, a playlist or an artist.')
    artist = about.split('·')[0].strip() if '·' in about else ''
    return f'{artist} - {title}' if artist and artist.lower() not in title.lower() else title


def candidates(name, n=5):
    """Possible YouTube and SoundCloud matches for the user to choose from."""
    out = []
    for where, search in (('YouTube', f'ytsearch{n}:'), ('SoundCloud', f'scsearch{n - 2}:')):
        r = run(_common() + ['--flat-playlist', '-j', '--', search + name], timeout=90)
        for line in r.stdout.decode('utf8', 'replace').splitlines():
            try: i = json.loads(line)
            except ValueError: continue
            url = i.get('webpage_url') or i.get('url')
            if url:
                out.append(dict(title=i.get('title') or '?', by=i.get('uploader') or i.get('channel') or '', seconds=int(i.get('duration') or 0), link=url, where=where))
    if not out:
        raise Problem(f'Nothing found for "{name}". Paste a YouTube or SoundCloud link.')
    return out


def download(link, say=lambda share, text: None, longest=LONGEST):
    """(path of the sound in a temporary folder, page info). The caller removes the folder."""
    r = run(_common() + ['-j', '--playlist-items', '1', '--', link], timeout=120)
    lines = r.stdout.decode('utf8', 'replace').splitlines()
    if r.returncode or not lines:
        raise Problem(_reason(r.stderr))
    info = json.loads(lines[0])
    if info.get('is_live'):
        raise Problem('A live broadcast cannot be used.')
    if (info.get('duration') or 0) > longest:
        raise Problem(f'This is longer than {longest // 60} minutes. Use one song.')
    work = Path(tempfile.mkdtemp(prefix='beatdecon-'))
    try:
        (work / 'page.json').write_text(json.dumps(info), 'utf8')
        p = subprocess.Popen(_common() + ['--load-info-json', str(work / 'page.json'), '-f', 'ba/b', '--newline', '--progress',
                             '--progress-template', 'download:%(progress._percent_str)s', '-o', str(work / 'sound.%(ext)s')],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, creationflags=NOWIN)
        said = b''
        for line in p.stdout:
            said += line
            m = re.fullmatch(rb'\s*([\d.]+)%\s*', line)
            if m: say(float(m[1]) / 100, 'Downloading')
        got = [f for f in work.iterdir() if f.name.startswith('sound.') and f.suffix != '.part']
        if p.wait() or not got:
            raise Problem(_reason(said))
        return got[0], info
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise


def licence_of(text):
    """(may it be used, words). Not known to be free means no."""
    t = (text or '').lower()
    if 'publicdomain/' in t or 'creative commons 0' in t or 'cc0' in t: return 'free', 'CC0 / public domain'
    if 'sampling+' in t or '-nc' in t or 'noncommercial' in t: return 'limited', 'Not for commercial use'
    if '-nd' in t or '-sa' in t: return 'limited', 'Creative Commons with conditions'
    if 'licenses/by/' in t or 'creative commons attribution' in t: return 'credit', 'Creative Commons: name the author'
    return 'no', 'NOT CLEARED'


def licence(info):
    if info.get('license'):
        return licence_of(info['license'])
    if info.get('extractor_key') == 'Freesound':
        try: links = set(re.findall(r'creativecommons\.org/[a-z/+-]+', html.unescape(_page(info['webpage_url']))))
        except OSError: links = ()
        if len(links) == 1:
            return licence_of(links.pop())
    return licence_of('')
