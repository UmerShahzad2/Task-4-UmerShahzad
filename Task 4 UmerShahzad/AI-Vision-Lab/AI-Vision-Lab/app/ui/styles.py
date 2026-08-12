"""Custom CSS for the AI Vision Lab dashboard - modern, dark, professional."""

CUSTOM_CSS = """
<style>
    :root {
        --avl-bg: #0e1117;
        --avl-card: #161a23;
        --avl-border: #262b38;
        --avl-accent: #4f8cff;
        --avl-success: #38c976;
        --avl-warning: #f5a524;
        --avl-danger: #f56565;
        --avl-text-muted: #9aa4b2;
    }

    .avl-hero {
        padding: 1.4rem 1.6rem;
        border-radius: 14px;
        background: linear-gradient(135deg, #16213a 0%, #0e1117 100%);
        border: 1px solid var(--avl-border);
        margin-bottom: 1.2rem;
    }
    .avl-hero h1 {
        margin: 0;
        font-size: 1.9rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .avl-hero p {
        margin: 0.2rem 0 0 0;
        color: var(--avl-text-muted);
        font-size: 1.0rem;
    }

    .avl-card {
        background: var(--avl-card);
        border: 1px solid var(--avl-border);
        border-radius: 12px;
        padding: 1.1rem 1.3rem;
        margin-bottom: 1rem;
    }

    .avl-badge {
        display: inline-block;
        padding: 0.22rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.03em;
    }
    .avl-badge-success { background: rgba(56, 201, 118, 0.15); color: var(--avl-success); border: 1px solid rgba(56,201,118,0.35); }
    .avl-badge-warning { background: rgba(245, 165, 36, 0.15); color: var(--avl-warning); border: 1px solid rgba(245,165,36,0.35); }
    .avl-badge-danger  { background: rgba(245, 101, 101, 0.15); color: var(--avl-danger); border: 1px solid rgba(245,101,101,0.35); }
    .avl-badge-neutral { background: rgba(79, 140, 255, 0.15); color: var(--avl-accent); border: 1px solid rgba(79,140,255,0.35); }

    .avl-section-title {
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--avl-text-muted);
        margin-bottom: 0.4rem;
        font-weight: 600;
    }

    .avl-suggestion {
        padding: 0.5rem 0.8rem;
        border-left: 3px solid var(--avl-warning);
        background: rgba(245, 165, 36, 0.08);
        border-radius: 4px;
        margin-bottom: 0.4rem;
        font-size: 0.92rem;
    }

    footer {visibility: hidden;}
    #MainMenu {visibility: hidden;}
</style>
"""


def status_badge(status: str) -> str:
    """Return an HTML badge span for a VALIDATED / LOW CONFIDENCE style status."""
    mapping = {
        "VALIDATED": "avl-badge-success",
        "READY": "avl-badge-success",
        "LOW CONFIDENCE": "avl-badge-warning",
        "WARNING": "avl-badge-warning",
        "ERROR": "avl-badge-danger",
    }
    css_class = mapping.get(status, "avl-badge-neutral")
    return f'<span class="avl-badge {css_class}">{status}</span>'
