# Test fixtures

`record_filings.py` stores SEC filings of NVIDIA, Microsoft and Intel in `filings/`, unchanged and compressed with gzip. The companies wrote these filings. The folder also holds the listing pages that the SEC made: one submissions page per company and one index page per 8-K. The MIT licence of this repo does not cover any of them.

## Record the filings

The owner runs the recorder once, by hand. It needs network and `edgar.user_agent` in a config file outside the repo. The variable `THESISCHECK_CONFIG` names that file.

1. `cd` into the worktree. The path in the command is relative to it.
2. Run the recorder:

   ```bash
   uv run -q --no-sync python tests/fixtures/record_filings.py
   ```

3. Paste only the lines below the command.

Git ignores `tests/fixtures/filings/`. Never commit the recorded files. Without them, the tests of the recorded filings skip.

Never paste these lines. Python and uv print full paths before the script starts:

- a line that says `can't open file`
- a `Building` or `Using CPython` line
- the shell prompt

## Find a page from its label

The recorder names a page by a label and never prints its URL. The SEC chooses the URL, and it knows your user agent. The file names in `filings/` use the same labels, with hyphens.

| Label | Page |
| --- | --- |
| `SEC ticker list` | `https://www.sec.gov/files/company_tickers.json` |
| `MSFT submissions` | `https://data.sec.gov/submissions/CIK<number>.json`. The number is `cik_str` of the ticker in the ticker list, with zeros in front up to 10 digits. |
| `MSFT 10-K 2` | The second newest 10-K of Microsoft. Search the ticker on EDGAR and list its 10-K filings, newest first. Do not count amendments (`10-K/A`). |
| `MSFT 8-K 1` | The newest 8-K with Item 2.02. |
| `MSFT 8-K 1 index` | The index page of that 8-K, which lists its documents. |
| `MSFT 8-K 1 exhibit 2` | The second row of that index page with a type that starts with `EX-99`. |

If the recorder wrote the set, `filings/manifest.json` holds the URL of each file.

## When the recorder refuses a private string

Before the first write, the recorder searches each page and the manifest for your user name, your home path, the repo path, and `edgar.user_agent`: the whole text, the address and the name. It also searches the text with JSON escapes, HTML entities, tags and percent encoding removed. It ignores case and the amount of white space. The line gives the file and the kind of string, never the string.

- `(name in the user agent)` means that the page really holds that text. The text can also be part of a longer word, so a short name can match a normal page. Open the page and search for the name. If the match is a normal word, use a longer name in `edgar.user_agent`.
- `holds a NUL byte` means that the page is not UTF-8 text, for example UTF-16. The search cannot read it.
- `cannot be searched` means that the page holds a number that is too long, or JSON that is nested too deep.

A page in the older encoding cp1252 is accepted, because a filing can use it.

## SEC formats that the first live run tests

Nobody has checked these formats against the live site. If a page does not match, the recorder prints one line and writes nothing, except in the row marked "no check". The line holds the label of the page and, for a format, the field. A page that does not match is not cached. If a wrong page is already in the cache, the line says what to delete.

The tests are in `tests/test_record_filings_errors.py`, unless the row names another file.

| Page | Assumption | Test |
| --- | --- | --- |
| Ticker list | A row holds `ticker`, `cik_str` and `title`. | `test_names_ticker_list_and_fields_when_no_row_has_them` |
| Submissions | The page is a JSON object, and `cik` is the CIK in the URL. | `test_names_submissions_page_and_field_when_its_format_differs` |
| Submissions | `filings.recent` holds the lists `form`, `filingDate`, `accessionNumber`, `primaryDocument` and `items`, with one value per filing. | `test_names_submissions_page_and_field_when_its_format_differs` |
| Submissions | `filingDate` is YYYY-MM-DD. `accessionNumber` is 10, 2 and 6 digits with hyphens. `primaryDocument` is a file name without a folder. | `test_names_submissions_page_when_a_row_is_wrong` |
| Submissions | `items` holds item numbers with commas between them. White space is allowed. An 8-K has at least one item. | `test_names_submissions_page_when_a_row_is_wrong`, `test_records_newest_results_when_items_hold_white_space` |
| Submissions | `filings.recent` goes back far enough for two 10-K. The recorder does not read the older pages in `filings.files`. | `TestMissing` in `tests/test_record_filings.py` |
| Submissions | An amended filing has `/A` at the end of `form`. | No check. The recorder cannot see an amendment that SEC lists as an original. |
| Index | The page is at `<accession>-index.htm` in the filing folder and holds the accession without hyphens. | `test_names_page_when_server_answers_an_error_status`, `test_requests_page_again_when_body_without_error_title_is_not_the_page` |
| Index | The third cell of a row links the file and the fourth cell holds its type. The row of the primary document has the type 8-K. | `test_names_index_page_when_no_row_holds_the_primary_document` |
| Index | An exhibit has the type `EX-99` or `EX-99.<number>`, and a link. | `test_names_index_page_when_exhibit_type_has_another_form`, `test_names_index_page_when_exhibit_has_no_link` |
| Document, exhibit | The page has an `<html>` tag. | `test_refuses_page_when_only_its_html_tag_is_missing` in `tests/test_recorded_content.py` |
| Document, exhibit | Hidden XBRL facts are inside `ix:header`. The check skips them. | `test_ignores_form_when_it_is_hidden_or_part_of_a_word` in `tests/test_recorded_content.py` |
| Each page | The page has at most 32 MiB. | `test_names_page_when_it_is_larger_than_the_limit` |
| Document | The first form that the text names is the form of the filing, without `/A`. The text holds the company name. | `test_recorder_writes_and_caches_nothing_when_a_page_with_digits_is_wrong` in `tests/test_recorded_content.py` |
| Exhibit | The text holds the company name, `revenue` and a dollar amount. | The same test |
| Document, exhibit | The page does not hold `Document Format Files`, the heading of an index page. | The same test |

A correct exhibit without `revenue` or a dollar amount stops the run. Then the rule is wrong, not the page. Report the line and change the rule in `check_document`.

These wrong pages pass each check:

- A notice that names the right form first, and the company.
- An amendment with a cover that states the form without `/A`, if SEC lists it as an original.
- A document or an exhibit of the same company and type from another period.
