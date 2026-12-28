S1 = """On this page, each legend item is exactly one graphic (color chip, pattern box, line, point, arrow, or any other symbol) plus the text that explains that graphic.
Report the first line of that text verbatim, and kind (rect for a rectangular chip, non_rect otherwise).

Report only text that a graphic stands for. Skip:
- page titles, captions, indexes, and correlation charts
- stratigraphic or age headings and formation names that head a group of rows
- text printed inside a graphic (map-unit codes, letters, numbers)

If a graphic has no text of its own, skip it.
Return JSON only: {"entries":[{"desc_first_line":"...","kind":"rect"|"non_rect"}]}"""


TEXT = """{context}

For each ref below, transcribe the full description that starts with the given first line. Exclude any separate geologic code. Merge end-of-line hyphenation.
Rows:
{rows}
Return JSON only: {"rows":[{"ref":"u00","desc_text":"..."}]}"""


TEXT_WITH_BOX = """{context}

For each ref below, transcribe the full description that starts with the given first line and output the bounding box covering all lines of that description. Exclude any separate geologic code. Merge end-of-line hyphenation. Do not include the graphic symbol in the description box.
Rows:
{rows}
Return JSON only: {"rows":[{"ref":"u00","desc_text":"...","desc_box":[x1,y1,x2,y2]}]} with 0-1000 coordinates relative to this image."""


SYMBOL = """{context}

For each ref below, the first-line description box is given in 0-1000 relative to this image.
Output the bbox of the graphic symbol belonging to that row. The symbol may be a chip, line, point, or arrow, and may sit anywhere relative to the text line. Include all of its strokes. Do not box the text or the given first-line box.
Rows:
{rows}
Return JSON only: {"rows":[{"ref":"u00","symbol_box":[x1,y1,x2,y2]}]} with 0-1000 coordinates relative to this image."""


S3_LAYOUT = """You are performing rectangular layout partitioning on a geological map legend.

Treat this as a layout-analysis task, not independent object detection. Divide the original page into useful rectangular subimages for detailed reading. You are given the already detected first-line description anchors. Each anchor has a stable entry ID, OCR text, and a reference box. The anchor marks only the first text line; it is not a complete legend unit or a required subimage boundary.

Hard layout constraints:
1. Subimages must not overlap. Their shared edges may touch, but no region may claim pixels belonging to another subimage.
2. Cover essentially the entire original page from edge to edge. The union of all subimages should approach [0, 0, 1000, 1000]. Do not leave unexplained horizontal or vertical gaps between subimages. Small gaps caused only by coordinate rounding are acceptable.
3. Every input entry must be assigned exactly once. Do not invent entry IDs.
4. Each subimage should contain at most 6 assigned legend entries. Aim for 5-6 entries per subimage when the layout permits; fewer entries are allowed to preserve complete units or respect column boundaries. Split any larger group horizontally instead of leaving it in one subimage.

Use this partition order:
1. First partition vertically into columns from left to right. For each column, identify its complete description text blocks, including continuation lines, and place the column's right boundary at the rightmost edge of those description blocks. Do not use only the first-line anchor boxes to determine this boundary, and do not cut through a description block.
2. After the column boundaries are fixed, partition each column independently into horizontal subimages from top to bottom. Do not begin with full-width horizontal bands across multiple columns.
3. Preserve whole-page coverage by assigning inter-column and outer margins to an adjacent region without creating overlap.

Content requirements:
- Include each assigned entry's graphic symbol and full description, including all continuation lines.
- Keep every complete legend unit within one subimage; do not cut a unit at a subimage boundary.
- Avoid mixing unrelated columns when the layout permits, but non-overlap and whole-page coverage take precedence over trimming each box tightly around content.
- Split dense pages into several readable subimages. Avoid returning only the whole page and avoid unnecessary tiny fragments.

This is a page partition: titles, headings, blank areas, and other content between anchors must also belong to a subimage. Do not merely draw independent boxes around detected anchors. Extend subimages to shared boundaries and the outer page edges, using the visible layout to choose those boundaries. Pure background/margin regions that contain no anchor may have empty entry_ids.

Coordinates use the original image's 0-1000 normalized system: [x_min, y_min, x_max, y_max], with the origin at the upper-left. Return JSON only:
{"chunks":[{"chunk_id":"c00","entry_ids":["u00","u01"],"bbox":[0,0,500,500]}]}

Entries:
{entries}
"""
