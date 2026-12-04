import click
import os
import sys
import logging
from datetime import datetime
from salmon.core.runner import Runner
from salmon.utils.config import load_global_config

@click.group(help="SALMON: Southeast Asia Large Scale Monitoring tool")
def main():
    """SALMON: Southeast Asia Large Scale Monitoring tool CLI"""
    pass

@main.command()
@click.argument('recipe_path', type=click.Path(exists=True))
@click.option('--date', type=click.DateTime(formats=["%Y-%m-%d"]), required=True,
              help="Target date (forecast init date) in YYYY-MM-DD format.")
@click.option('--model', type=str, default=None,
              help="Optional model selector (e.g. mogreps, gpm, ifs) to run only matching tasks.")
@click.option('--debug', is_flag=True, help="Enable debug logging.")
@click.option('--rebuild', is_flag=True, help="Rebuild derived products from available raw inputs.")
def run(recipe_path, date, model, debug, rebuild):
    """Execute a SALMON analysis recipe for a specific date."""
    try:
        runner = Runner(recipe_path, date, model=model, debug=debug, rebuild=rebuild)
        runner.run()
    except Exception as e:
        click.echo(f"Run failed: {e}", err=True)
        sys.exit(1)

if __name__ == "__main__":
    main()
