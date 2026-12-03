//! Input-completion picker (TUI side): the catalog lives in
//! `llung_client::completion` (B1 slice 7); this module only renders
//! it and re-exports the data types so existing call sites are stable.

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;

use crate::theme::{Role, Theme};

pub use llung_client::completion::{Completion, Item, MAX_VISIBLE, for_input, for_path_field};

/// Render the picker into its own rect: a title border row
/// (" spawn · backend ") then the selectable items with the detail
/// column right-aligned. Draws only `area` — whatever surrounds it
/// renders exactly as it would without a picker.

pub fn render_picker(buf: &mut Buffer, area: Rect, comp: &Completion, theme: &Theme) {
    if area.height == 0 || area.width < 6 {
        return;
    }
    use unicode_width::UnicodeWidthStr;
    let panel_bg = theme.bg(Role::Panel);
    let buf_area = *buf.area();

    let x0 = area.x.min(buf_area.width);
    let y0 = area.y.min(buf_area.height);
    let x1 = (area.x + area.width).min(buf_area.width);
    let y1 = (area.y + area.height).min(buf_area.height);

    for y in y0..y1 {
        for x in x0..x1 {
            if let Some(cell) = buf.cell_mut((x, y)) {
                cell.reset();
                cell.set_bg(panel_bg);
            }
        }
    }

    // Title row: a border line with the completion context embedded.
    let border = theme.style(Role::BorderAccent);
    for x in x0..x1 {
        if let Some(cell) = buf.cell_mut((x, y0)) {
            cell.set_symbol("─");
            cell.set_style(border);
        }
    }
    let title = format!(" {} ", comp.title);
    buf.set_stringn(
        x0 + 1,
        y0,
        &title,
        (x1 - x0).saturating_sub(2) as usize,
        theme.style(Role::PanelTitle),
    );

    // Item rows, scrolled so the selection stays visible.
    let rows = (y1 - y0).saturating_sub(1) as usize;
    if rows == 0 {
        return;
    }
    let start = if comp.selected >= rows {
        comp.selected + 1 - rows
    } else {
        0
    };
    for (row, item) in comp.items[start..].iter().take(rows).enumerate() {
        let y = y0 + 1 + row as u16;
        let selected = start + row == comp.selected;
        let style = if selected {
            theme.style(Role::ActiveItem)
        } else {
            theme.style(Role::InactiveItem)
        };
        buf.set_stringn(x0 + 1, y, "› ", (x1 - x0 - 1) as usize, style);
        // Reserve the rightmost 16 columns for the detail.
        let label_max = (x1.saturating_sub(x0 + 3 + 16)) as usize;
        buf.set_stringn(x0 + 3, y, &item.label, label_max, style);
        if !item.detail.is_empty() {
            let dw = item.detail.width() as u16;
            let dx = x1.saturating_sub(1 + dw);
            if dx > x0 + 3 {
                buf.set_stringn(
                    dx,
                    y,
                    &item.detail,
                    (x1 - 1 - dx) as usize,
                    theme.style(Role::Dim),
                );
            }
        }
    }
}

