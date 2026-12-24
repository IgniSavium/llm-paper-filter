[霞鹜文楷 Medium](https://github.com/lxgw/LxgwWenKai/blob/main/fonts/TTF/LXGWWenKai-Medium.ttf)
is distributed under the [SIL Open Font License 1.1](OFL.txt).
The Pages headings use a small web subset. To include new heading characters,
update headings.txt and run the following command here with fonttools and Brotli installed.

```sh
pyftsubset LXGWWenKai-Medium.ttf --flavor=woff2 --output-file=headings.woff2 --text-file=headings.txt --no-hinting
```
