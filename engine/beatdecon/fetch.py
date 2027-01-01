"""Links. YouTube and SoundCloud through yt-dlp. A Spotify link only gives the song's name: its sound is protected and is left alone."""
import hashlib, html, json, os, re, shutil, subprocess, tempfile, time, urllib.request
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from .audio import ENGINE, NOWIN, Problem, length, run, tool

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


JS = ENGINE / 'bin' / 'js' / 'deno.exe'             # only for a second try: it makes every page 2 to 3 seconds slower


def _common(js=False):
    return [tool('yt-dlp'), *(['--js-runtimes', f'deno:{JS}'] if js and JS.is_file() else []), '--ignore-config', '--no-playlist', '--no-warnings', '--encoding', 'utf-8',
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


def start_of(link):
    """A link that was shared 'at this moment' carries its own in point."""
    m = re.search(r'[?&#](?:t|start)=(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s?)?(?:&|$)', link); return sum(int(v or 0) * k for v, k in zip(m.groups(), (3600, 60, 1))) if m else 0


def _note(link): return Path(tempfile.gettempdir()) / f'beatdecon-page-{hashlib.sha1(link.encode()).hexdigest()[:16]}.json'


def page(link, js=False):
    """What yt-dlp knows about the page. Kept for half an hour, so that looking first costs nothing later."""
    f = _note(link)
    try:
        if time.time() - f.stat().st_mtime < 1800: return json.loads(f.read_text('utf8'))
    except (OSError, ValueError): pass
    for js in (js, True):
        r = run(_common(js) + ['-j', '--playlist-items', '1', '--', link], timeout=120); lines = r.stdout.decode('utf8', 'replace').splitlines()
        if js or not r.returncode and lines or re.search(rb'(?i)private|removed|terminated|404', r.stderr): break
    if r.returncode or not lines: raise Problem(_reason(r.stderr))
    info = json.loads(lines[0])
    if info.get('is_live'): raise Problem('A live broadcast cannot be used.')
    try: f.write_text(json.dumps(info), 'utf8')
    except OSError: pass
    return info


def _get(info, work, say, more=()):
    (work / 'page.json').write_text(json.dumps(info), 'utf8')
    p = subprocess.Popen(_common() + ['--load-info-json', str(work / 'page.json'), '-f', 'ba/b', '-N', '4', '--newline', '--progress', *more,
                         '--progress-template', 'download:%(progress._percent_str)s', '-o', str(work / 'sound.%(ext)s')], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, creationflags=NOWIN)
    said = b''
    for line in p.stdout:
        said += line; m = re.fullmatch(rb'\s*([\d.]+)%\s*', line)
        if m: say(float(m[1]) / 100, 'Downloading')
    got = [f for f in work.iterdir() if f.name.startswith('sound.') and f.suffix != '.part']
    return (None if p.wait() or not got else got[0]), said


def download(link, say=lambda share, text: None, longest=LONGEST, part=None):
    """(path of the sound in a temporary folder, page info, second of the song where the file begins). The caller removes the folder.
    part: (from, to or None) in seconds. Of a long page only that part is downloaded; a short song is fetched whole, which is faster, and cut here."""
    info = page(link); total = float(info.get('duration') or 0); a, b = part or (0, None); b = min(b or total or a + longest, total or 1e9)
    if total and a >= total - 1: raise Problem('The in point is after the end of the song.')
    if (b - a if part else total) > longest: raise Problem(f'This is longer than {longest // 60} minutes. Choose a part of it with In and Out.')
    work = Path(tempfile.mkdtemp(prefix='beatdecon-')); said = b''
    clean = lambda: [q.unlink() for q in work.glob('sound.*')]
    try:
        for turn in range(4):                                          # YouTube now and then refuses a good request and takes the next one
            if turn: clean(); time.sleep(1.5 * turn); say(.05, 'Trying again')
            if turn in (1, 3): _note(link).unlink(missing_ok=True); info = page(link, True)
            if part and total > 1800 and b - a < .5 * total and turn < 3:
                say(.05, 'Downloading only your part'); want = [max(0., a - 3), min(total, b + 2)]; f, said = _get(info, work, say, ['--download-sections', f'*{want[0]:.2f}-{want[1]:.2f}'])
                if f: long = length(f); first = want[1] - long          # it ends where it should, and begins where the page's sound could be cut
                if f and -.3 < want[0] - first < 12: return f, info, max(0., first)
                continue
            f, said = _get(info, work, say)
            if f: return f, info, 0.
            if b'403' not in said and b'timed out' not in said and b'reset' not in said and turn: break
        _note(link).unlink(missing_ok=True); raise Problem(_reason(said))
    except BaseException:
        shutil.rmtree(work, ignore_errors=True); raise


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
