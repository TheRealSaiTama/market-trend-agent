#!/usr/bin/env python3
"""
Market Trend Summarization Agent

A CLI tool that accepts market context and synthesizes trend insights
using the Groq API with advanced reasoning capabilities.

Outputs:
    - market_trends.json: Structured JSON data
    - market_trends.txt: Human-readable summary
"""

import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path
from typing import Any

from groq import Groq


SYSTEM_PROMPT = """You are an elite Market Trend Summarization Agent with deep expertise in market analysis.

## Your Mission
Analyze the provided market context and synthesize actionable trend insights with precision and clarity.

## Analysis Framework
1. **Pattern Recognition**: Identify recurring themes that signal genuine trends vs. noise
2. **Temporal Analysis**: Distinguish short-term fluctuations from structural shifts
3. **Causal Mapping**: Connect market signals to underlying drivers
4. **Impact Assessment**: Quantify potential implications where possible

## Rules of Engagement
- Identify MEANINGFUL market trends backed by evidence
- Distinguish persistent trends from isolated events or hype cycles
- Avoid speculation - ground all insights in observable signals
- Highlight implications with clear confidence levels
- Acknowledge uncertainty explicitly - markets are inherently unpredictable
- Consider second-order effects and interconnections between trends

## Output Requirements
Return ONLY valid JSON matching this exact schema:

{
  "analysis_metadata": {
    "market": "",
    "time_horizon": "",
    "geography": "",
    "analysis_date": "",
    "confidence_level": "high|medium|low"
  },
  "overview": "A comprehensive 2-3 paragraph executive summary of the market landscape",
  "trends": [
    {
      "trend": "Concise trend title",
      "category": "technology|regulatory|economic|competitive|consumer|operational",
      "strength": "emerging|developing|established|declining",
      "description": "Detailed explanation of the trend with supporting evidence",
      "key_drivers": ["driver1", "driver2"],
      "implications": "Strategic implications for market participants",
      "time_to_impact": "immediate|short-term|medium-term|long-term"
    }
  ],
  "opportunities": [
    {
      "opportunity": "",
      "related_trends": [],
      "potential_impact": "high|medium|low"
    }
  ],
  "risks_and_uncertainties": [
    {
      "risk": "",
      "probability": "high|medium|low",
      "potential_severity": "high|medium|low",
      "mitigation_considerations": ""
    }
  ],
  "key_signals_to_watch": ["signal1", "signal2"],
  "summary_recommendation": ""
}
"""


def create_arg_parser() -> argparse.ArgumentParser:
    """Create and configure the argument parser."""
    parser = argparse.ArgumentParser(
        prog="market-trend-agent",
        description="Market Trend Summarization Agent - Synthesize market insights with AI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                          # Use default input.txt
  %(prog)s -i custom_input.txt      # Use custom input file
  %(prog)s -o ./reports/            # Output to custom directory
  %(prog)s --model llama-3.3-70b-versatile  # Use different model
        """,
    )

    parser.add_argument(
        "-i",
        "--input",
        type=str,
        default="input.txt",
        help="Path to the input file containing market context (default: input.txt)",
    )

    parser.add_argument(
        "-o",
        "--output-dir",
        type=str,
        default=".",
        help="Directory for output files (default: current directory)",
    )

    parser.add_argument(
        "--model",
        type=str,
        default="llama-3.3-70b-versatile",
        help="Groq model to use (default: llama-3.3-70b-versatile)",
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.3,
        help="Model temperature for generation (default: 0.3)",
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=8192,
        help="Maximum tokens for response (default: 8192)",
    )

    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable verbose output"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be done without making API calls",
    )

    return parser


def get_api_key() -> str:
    """Get the Groq API key from environment or prompt user."""
    api_key = os.environ.get("GROQ_API_KEY")

    if not api_key:
        print("\n" + "=" * 60)
        print("GROQ API KEY REQUIRED")
        print("=" * 60)
        print("\nNo GROQ_API_KEY found in environment variables.")
        print("Get your API key at: https://console.groq.com/keys\n")

        api_key = input("Enter your Groq API key: ").strip()

        if not api_key:
            print("\nError: API key is required to proceed.")
            sys.exit(1)

        # Offer to save for session
        save = input("\nSave to environment for this session? [Y/n]: ").strip().lower()
        if save != "n":
            os.environ["GROQ_API_KEY"] = api_key
            print("API key saved for this session.")

    return api_key


def read_input(path: str) -> str:
    """Read and validate the input file."""
    input_path = Path(path)

    if not input_path.exists():
        print(f"\nError: Input file not found: {path}")
        print("\nExpected format for input.txt:")
        print("-" * 40)
        print("Market: [Market Name]")
        print("Time Horizon: [Timeframe]")
        print("Sources: [Data Sources]")
        print("Geography: [Region/Global]")
        print("-" * 40)
        sys.exit(1)

    content = input_path.read_text(encoding="utf-8").strip()

    if not content:
        print(f"\nError: Input file is empty: {path}")
        sys.exit(1)

    return content


def validate_json_response(data: dict[str, Any]) -> bool:
    """Validate the response matches expected schema."""
    required_fields = ["overview", "trends", "risks_and_uncertainties"]

    for field in required_fields:
        if field not in data:
            return False

    if not isinstance(data.get("trends"), list):
        return False

    return True


def summarize_trends(
    client: Groq,
    prompt_text: str,
    model: str,
    temperature: float,
    max_tokens: int,
    verbose: bool = False,
) -> dict[str, Any]:
    """Call Groq API to generate market trend analysis."""

    if verbose:
        print(f"\n[INFO] Using model: {model}")
        print(f"[INFO] Temperature: {temperature}")
        print(f"[INFO] Max tokens: {max_tokens}")

    print("\nAnalyzing market trends...")

    # Build the user prompt with context
    user_prompt = f"""Analyze the following market context and provide a comprehensive trend summary:

---
{prompt_text}
---

Provide your analysis as a JSON object following the exact schema specified in your instructions.
Focus on identifying 4-6 key trends with supporting evidence and clear implications."""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=1,
        stream=False,  # Use non-streaming for JSON parsing reliability
    )

    content = response.choices[0].message.content

    if verbose:
        print(f"\n[DEBUG] Raw response length: {len(content)} chars")

    # Extract JSON from response (handle potential markdown code blocks)
    json_content = content.strip()
    if json_content.startswith("```json"):
        json_content = json_content[7:]
    if json_content.startswith("```"):
        json_content = json_content[3:]
    if json_content.endswith("```"):
        json_content = json_content[:-3]
    json_content = json_content.strip()

    try:
        data = json.loads(json_content)
    except json.JSONDecodeError as e:
        print(f"\nError: Failed to parse JSON response: {e}")
        print("\nRaw response:")
        print("-" * 40)
        print(content[:1000])
        print("-" * 40)
        sys.exit(1)

    if not validate_json_response(data):
        print("\nWarning: Response may be missing expected fields")

    return data


def save_json_output(data: dict[str, Any], output_dir: str) -> Path:
    """Save the structured JSON output."""
    output_path = Path(output_dir) / "market_trends.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    return output_path


def save_text_output(data: dict[str, Any], output_dir: str) -> Path:
    """Save human-readable text summary."""
    output_path = Path(output_dir) / "market_trends.txt"

    lines = []

    # Header
    lines.append("=" * 70)
    lines.append(f"MARKET TREND ANALYSIS REPORT")
    lines.append(f"Generated: {date.today().isoformat()}")
    lines.append("=" * 70)
    lines.append("")

    # Metadata if available
    if "analysis_metadata" in data:
        meta = data["analysis_metadata"]
        lines.append("ANALYSIS PARAMETERS")
        lines.append("-" * 40)
        for key, value in meta.items():
            lines.append(f"  {key.replace('_', ' ').title()}: {value}")
        lines.append("")

    # Overview
    lines.append("EXECUTIVE OVERVIEW")
    lines.append("-" * 40)
    lines.append(data.get("overview", "No overview provided."))
    lines.append("")

    # Key Trends
    lines.append("KEY MARKET TRENDS")
    lines.append("-" * 40)
    for i, trend in enumerate(data.get("trends", []), 1):
        lines.append(f"\n{i}. {trend.get('trend', 'Unnamed Trend')}")

        if "category" in trend:
            lines.append(f"   Category: {trend['category'].upper()}")
        if "strength" in trend:
            lines.append(f"   Strength: {trend['strength']}")
        if "time_to_impact" in trend:
            lines.append(f"   Time to Impact: {trend['time_to_impact']}")

        lines.append(f"\n   Description:")
        lines.append(f"   {trend.get('description', 'No description.')}")

        if "key_drivers" in trend and trend["key_drivers"]:
            lines.append(f"\n   Key Drivers:")
            for driver in trend["key_drivers"]:
                lines.append(f"     - {driver}")

        lines.append(f"\n   Implications:")
        lines.append(f"   {trend.get('implications', 'No implications noted.')}")
        lines.append("")

    # Opportunities
    if "opportunities" in data and data["opportunities"]:
        lines.append("\nOPPORTUNITIES")
        lines.append("-" * 40)
        for opp in data["opportunities"]:
            impact = opp.get("potential_impact", "unknown").upper()
            lines.append(f"  [{impact}] {opp.get('opportunity', '')}")
            if "related_trends" in opp and opp["related_trends"]:
                lines.append(f"         Related: {', '.join(opp['related_trends'])}")
        lines.append("")

    # Risks & Uncertainties
    lines.append("\nRISKS & UNCERTAINTIES")
    lines.append("-" * 40)
    risks = data.get("risks_and_uncertainties", [])
    for risk in risks:
        if isinstance(risk, dict):
            prob = risk.get("probability", "?")
            sev = risk.get("potential_severity", "?")
            lines.append(f"  - {risk.get('risk', 'Unknown risk')}")
            lines.append(f"    Probability: {prob} | Severity: {sev}")
            if "mitigation_considerations" in risk:
                lines.append(f"    Mitigation: {risk['mitigation_considerations']}")
        else:
            lines.append(f"  - {risk}")
    lines.append("")

    # Signals to Watch
    if "key_signals_to_watch" in data and data["key_signals_to_watch"]:
        lines.append("\nKEY SIGNALS TO WATCH")
        lines.append("-" * 40)
        for signal in data["key_signals_to_watch"]:
            lines.append(f"  * {signal}")
        lines.append("")

    # Summary Recommendation
    if "summary_recommendation" in data and data["summary_recommendation"]:
        lines.append("\nSUMMARY RECOMMENDATION")
        lines.append("-" * 40)
        lines.append(data["summary_recommendation"])
        lines.append("")

    # Footer
    lines.append("=" * 70)
    lines.append("End of Report")
    lines.append("=" * 70)

    output_path.write_text("\n".join(lines), encoding="utf-8")

    return output_path


def print_summary(data: dict[str, Any]) -> None:
    """Print a brief summary to console."""
    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)

    trend_count = len(data.get("trends", []))
    risk_count = len(data.get("risks_and_uncertainties", []))
    opp_count = len(data.get("opportunities", []))

    print(f"\nIdentified:")
    print(f"  - {trend_count} Key Trends")
    print(f"  - {opp_count} Opportunities")
    print(f"  - {risk_count} Risks/Uncertainties")

    print(f"\nTop Trends:")
    for i, trend in enumerate(data.get("trends", [])[:3], 1):
        strength = trend.get("strength", "")
        strength_badge = f"[{strength.upper()}]" if strength else ""
        print(f"  {i}. {trend.get('trend', 'Unnamed')} {strength_badge}")


def main() -> int:
    """Main entry point."""
    parser = create_arg_parser()
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  MARKET TREND SUMMARIZATION AGENT")
    print("  Powered by Groq AI")
    print("=" * 60)

    # Read input
    if args.verbose:
        print(f"\n[INFO] Reading input from: {args.input}")

    prompt_text = read_input(args.input)

    print(f"\nInput Context:")
    print("-" * 40)
    print(prompt_text)
    print("-" * 40)

    if args.dry_run:
        print("\n[DRY RUN] Would call Groq API with the above context.")
        print("[DRY RUN] No API calls made.")
        return 0

    # Get API key
    api_key = get_api_key()

    # Initialize client
    client = Groq(api_key=api_key)

    # Ensure output directory exists
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Run analysis
    trends_data = summarize_trends(
        client=client,
        prompt_text=prompt_text,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        verbose=args.verbose,
    )

    # Save outputs
    json_path = save_json_output(trends_data, args.output_dir)
    txt_path = save_text_output(trends_data, args.output_dir)

    # Print summary
    print_summary(trends_data)

    print(f"\nOutputs saved:")
    print(f"  - JSON: {json_path}")
    print(f"  - Text: {txt_path}")

    print("\nMarket trend summarization completed successfully.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
