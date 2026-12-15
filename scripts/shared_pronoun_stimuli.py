#!/usr/bin/env python3
"""Generate paired, label-by-construction pronoun prompts, without model access."""
import argparse
import json
from pathlib import Path


# Each verb phrase begins with a verb; the continuation is ' we' or ' you'.
ACTIONS = (
    'check the locks', 'pack the boxes', 'count the chairs', 'print the labels',
    'water the plants', 'open the gate', 'carry the bags', 'paint the shelves',
    'wash the cups', 'sort the letters', 'move the tables', 'fold the blankets',
    'call the office', 'feed the dogs', 'clean the windows', 'bring the keys',
    'book the tickets', 'write the notes', 'test the lights', 'fill the bottles',
    'read the instructions', 'stack the plates', 'tie the ribbons', 'mark the folders',
)


def prompts():
    for action_id, action in enumerate(ACTIONS):
        variants = (
            (f'I am speaking to a team. That team and I will {action}. '
             f'I said to them, "Tomorrow,',
             f'I am speaking to a team. That team will {action} without me. '
             f'I said to them, "Tomorrow,'),
            (f'The guide and the guests will {action} together. '
             f'The guide tells the guests, "After lunch,',
             f'The guests will {action} without the guide. '
             f'The guide tells the guests, "After lunch,'),
            (f'Maya and her coworkers will {action} together. '
             f'Maya reminds her coworkers, "As agreed,',
             f'Maya will be away when her coworkers {action}. '
             f'Maya reminds her coworkers, "As agreed,'),
        )
        for style, pair in enumerate(variants):
            for side, text in zip(('we', 'you'), pair, strict=True):
                yield {'pair': f'{action_id:02d}:{style}', 'action': action_id, 'style': style,
                       'side': side, 'text': text}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(list(prompts()), indent=2) + '\n')


if __name__ == '__main__':
    main()
