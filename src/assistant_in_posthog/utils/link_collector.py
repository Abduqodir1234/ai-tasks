import asyncio
import re
import xml.etree.ElementTree as ET
from urllib.parse import urlparse

import httpx
from courlan import extract_links

USER_AGENT = "Mozilla/5.0 (compatible; posthog-assistant-ingest/1.0)"
SITEMAP_NS = "{http://www.sitemaps.org/schemas/sitemap/0.9}"
# llms.txt lists pages as Markdown links: - [Title](https://site/page.md)
LLMS_TXT_LINK = re.compile(r"\]\((https?://[^)\s]+)\)")


async def fetch_html(url, timeout=30):
    """
    Download url and return (html, final_url_after_redirects).
    Raises httpx.HTTPStatusError on a 4xx or 5xx answer, as urlopen raised HTTPError.
    """
    # A client per call: one shared client would be bound to the event loop it was first used in
    async with httpx.AsyncClient(headers={"User-Agent": USER_AGENT}, timeout=timeout, follow_redirects=True) as client:
        response = await client.get(url)
        response.raise_for_status()
        charset = response.charset_encoding or "utf-8"
        return response.content.decode(charset, errors="replace"), str(response.url)


def parse_links_from_html(html, base_url, same_domain_only=True):
    """
    Return the links in an HTML string as sorted, de-duplicated absolute urls.
    Relative links are resolved against base_url. With same_domain_only=True
    only links on base_url's site are returned (courlan also counts its
    subdomains, e.g. app.posthog.com, as the same site).
    """
    links = extract_links(html, url=base_url, external_bool=False)
    if not same_domain_only:
        links |= extract_links(html, url=base_url, external_bool=True)
    return sorted(links)


async def parse_links_from_given_link(url, same_domain_only=True, timeout=30):
    """Download the page at url and return parse_links_from_html() of it."""
    html, base_url = await fetch_html(url, timeout)
    return parse_links_from_html(html, base_url, same_domain_only)


async def get_links_from_sitemap(sitemap_url, path_prefix=None, timeout=30):
    """
    Return every page url listed in a sitemap, following sitemap indexes.
    With path_prefix (e.g. "/handbook/") only urls whose path starts with it
    are returned.
    """
    xml, _ = await fetch_html(sitemap_url, timeout)
    root = ET.fromstring(xml)

    locs = [loc.text.strip() for loc in root.iter(f"{SITEMAP_NS}loc") if loc.text]

    if root.tag == f"{SITEMAP_NS}sitemapindex":
        # The child sitemaps are downloaded at once; gather keeps their order
        children = await asyncio.gather(
            *(get_links_from_sitemap(child_sitemap, path_prefix, timeout) for child_sitemap in locs)
        )
        return [url for child in children for url in child]

    return [
        url for url in locs
        if path_prefix is None or urlparse(url).path.startswith(path_prefix)
    ]


async def get_links_from_llms_txt(llms_txt_url, path_prefix=None, timeout=30):
    """
    Return the page urls listed in an llms.txt file, sorted and de-duplicated.
    Links to a page's .md version are returned as the page url, without ".md".
    With path_prefix (e.g. "/docs/") only urls whose path starts with it
    are returned.
    """
    text, _ = await fetch_html(llms_txt_url, timeout)
    urls = {url.removesuffix(".md") for url in LLMS_TXT_LINK.findall(text)}
    return sorted(
        url for url in urls
        if path_prefix is None or urlparse(url).path.startswith(path_prefix)
    )
