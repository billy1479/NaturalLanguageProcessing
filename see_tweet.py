#!/usr/bin/env python3
"""
Tweet Information Parser for RumorEval Dataset

This script parses the RumorEval dataset structure and returns all information
associated with a given tweet ID, including:
- Source tweet data
- Reply tweets
- Conversation structure
- URL information
- Context files
- Annotation labels (if available)
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Any


class TweetParser:
    """Parser for RumorEval dataset tweets"""
    
    def __init__(self, base_path: str = "./rumorval"):
        """
        Initialize the parser with the base path to the rumorval directory
        
        Args:
            base_path: Path to the rumorval directory
        """
        self.base_path = Path(base_path)
        self.rumoureval_data_path = self.base_path / "rumoureval-data"
        self.traindev_path = self.base_path / "traindev"
        
        # Load annotation data if available
        self.annotations = self._load_annotations()
    
    def _load_annotations(self) -> Dict[str, str]:
        """Load all annotation files into a combined dictionary"""
        annotations = {}
        
        annotation_files = [
            "rumoureval-subtaskA-train.json",
            "rumoureval-subtaskA-dev.json",
            "rumoureval-subtaskB-train.json",
            "rumoureval-subtaskB-dev.json"
        ]
        
        for filename in annotation_files:
            filepath = self.traindev_path / filename
            if filepath.exists():
                try:
                    with open(filepath, 'r') as f:
                        data = json.load(f)
                        annotations.update(data)
                except Exception as e:
                    print(f"Warning: Could not load {filename}: {e}")
        
        return annotations
    
    def _find_tweet_folder(self, tweet_id: str) -> Optional[Path]:
        """
        Search for the folder containing the given tweet ID
        
        Args:
            tweet_id: The tweet ID to search for
            
        Returns:
            Path to the tweet folder or None if not found
        """
        # Search through all event folders
        for event_folder in self.rumoureval_data_path.iterdir():
            if event_folder.is_dir():
                tweet_folder = event_folder / tweet_id
                if tweet_folder.exists():
                    return tweet_folder
        
        return None
    
    def _load_json_file(self, filepath: Path) -> Optional[Dict]:
        """Load a JSON file and return its contents"""
        if filepath.exists():
            try:
                with open(filepath, 'r') as f:
                    return json.load(f)
            except Exception as e:
                print(f"Error loading {filepath}: {e}")
        return None
    
    def _load_tweet_data(self, tweet_folder: Path, tweet_id: str) -> Optional[Dict]:
        """Load tweet data from JSON file"""
        source_tweet_path = tweet_folder / "source-tweet" / f"{tweet_id}.json"
        if source_tweet_path.exists():
            return self._load_json_file(source_tweet_path)
        
        # Check if it's a reply tweet
        reply_path = tweet_folder / "replies" / f"{tweet_id}.json"
        if reply_path.exists():
            return self._load_json_file(reply_path)
        
        return None
    
    def _load_structure(self, tweet_folder: Path) -> Optional[Dict]:
        """Load conversation structure"""
        structure_path = tweet_folder / "structure.json"
        return self._load_json_file(structure_path)
    
    def _load_urls(self, tweet_folder: Path) -> Optional[List[Dict]]:
        """Load URL information"""
        urls_path = tweet_folder / "urls.dat"
        if not urls_path.exists():
            return None
        
        urls = []
        try:
            with open(urls_path, 'r') as f:
                for line in f:
                    parts = line.strip().split('\t')
                    if len(parts) == 3:
                        urls.append({
                            'md5_hash': parts[0],
                            'short_url': parts[1],
                            'long_url': parts[2]
                        })
        except Exception as e:
            print(f"Error loading URLs: {e}")
        
        return urls if urls else None
    
    def _load_replies(self, tweet_folder: Path) -> Dict[str, Dict]:
        """Load all reply tweets"""
        replies = {}
        replies_folder = tweet_folder / "replies"
        
        if replies_folder.exists():
            for reply_file in replies_folder.glob("*.json"):
                reply_id = reply_file.stem
                reply_data = self._load_json_file(reply_file)
                if reply_data:
                    replies[reply_id] = reply_data
        
        return replies
    
    def _load_context_files(self, tweet_folder: Path) -> Dict[str, List[str]]:
        """Load available context file information"""
        context_folder = tweet_folder / "context"
        context_info = {}
        
        if context_folder.exists():
            # List Wikipedia files
            wiki_files = list(context_folder.glob("wikipedia*"))
            if wiki_files:
                context_info['wikipedia_files'] = [f.name for f in wiki_files]
            
            # List URL context files
            url_files = [f for f in context_folder.iterdir() if f.is_file() and not f.name.startswith('wikipedia')]
            if url_files:
                context_info['url_context_files'] = [f.name for f in url_files]
        
        return context_info if context_info else {}
    
    def _flatten_structure(self, structure: Dict, level: int = 0) -> List[Dict]:
        """Flatten the conversation structure into a list with levels"""
        result = []
        
        for tweet_id, children in structure.items():
            result.append({
                'tweet_id': tweet_id,
                'level': level
            })
            
            if isinstance(children, dict) and children:
                result.extend(self._flatten_structure(children, level + 1))
        
        return result
    
    def get_tweet_info(self, tweet_id: str, include_replies: bool = True, 
                       include_context: bool = False) -> Optional[Dict[str, Any]]:
        """
        Get all information for a given tweet ID
        
        Args:
            tweet_id: The tweet ID to look up
            include_replies: Whether to include full reply tweet data
            include_context: Whether to include context file listings
            
        Returns:
            Dictionary containing all tweet information or None if not found
        """
        # First, try to find the source tweet folder
        tweet_folder = self._find_tweet_folder(tweet_id)
        
        # If not found as source, search in replies
        if not tweet_folder:
            for event_folder in self.rumoureval_data_path.iterdir():
                if event_folder.is_dir():
                    for source_folder in event_folder.iterdir():
                        if source_folder.is_dir():
                            reply_path = source_folder / "replies" / f"{tweet_id}.json"
                            if reply_path.exists():
                                tweet_folder = source_folder
                                is_reply = True
                                break
                    if tweet_folder:
                        break
        
        if not tweet_folder:
            return None
        
        # Build the result dictionary
        result = {
            'tweet_id': tweet_id,
            'event': tweet_folder.parent.name,
            'source_tweet_id': tweet_folder.name
        }
        
        # Check if this is the source tweet or a reply
        source_tweet_path = tweet_folder / "source-tweet" / f"{tweet_id}.json"
        is_source = source_tweet_path.exists()
        
        result['is_source_tweet'] = is_source
        
        # Load the tweet data
        if is_source:
            tweet_data = self._load_json_file(source_tweet_path)
        else:
            reply_path = tweet_folder / "replies" / f"{tweet_id}.json"
            tweet_data = self._load_json_file(reply_path)
        
        if tweet_data:
            result['tweet_data'] = tweet_data
            result['text'] = tweet_data.get('text', '')
            result['created_at'] = tweet_data.get('created_at', '')
            result['user'] = {
                'screen_name': tweet_data.get('user', {}).get('screen_name', ''),
                'name': tweet_data.get('user', {}).get('name', ''),
                'followers_count': tweet_data.get('user', {}).get('followers_count', 0)
            }
        
        # Add annotation if available
        if tweet_id in self.annotations:
            result['annotation'] = self.annotations[tweet_id]
        
        # Load conversation structure
        structure = self._load_structure(tweet_folder)
        if structure:
            result['conversation_structure'] = structure
            result['conversation_tree'] = self._flatten_structure(structure)
        
        # Load URLs
        urls = self._load_urls(tweet_folder)
        if urls:
            result['urls'] = urls
        
        # Load replies if requested
        if include_replies and is_source:
            replies = self._load_replies(tweet_folder)
            result['reply_count'] = len(replies)
            result['replies'] = {}
            
            for reply_id, reply_data in replies.items():
                reply_info = {
                    'text': reply_data.get('text', ''),
                    'created_at': reply_data.get('created_at', ''),
                    'user': reply_data.get('user', {}).get('screen_name', ''),
                }
                
                if reply_id in self.annotations:
                    reply_info['annotation'] = self.annotations[reply_id]
                
                result['replies'][reply_id] = reply_info
        
        # Load context information if requested
        if include_context:
            context_info = self._load_context_files(tweet_folder)
            if context_info:
                result['context_files'] = context_info
        
        return result
    
    def get_all_tweets_for_event(self, event_name: str) -> List[str]:
        """
        Get all source tweet IDs for a given event
        
        Args:
            event_name: Name of the event folder
            
        Returns:
            List of tweet IDs
        """
        event_path = self.rumoureval_data_path / event_name
        if not event_path.exists():
            return []
        
        return [folder.name for folder in event_path.iterdir() if folder.is_dir()]
    
    def search_by_text(self, search_term: str, event: Optional[str] = None) -> List[Dict]:
        """
        Search for tweets containing specific text
        
        Args:
            search_term: Text to search for
            event: Optional event name to limit search
            
        Returns:
            List of matching tweets with basic info
        """
        results = []
        search_term_lower = search_term.lower()
        
        events_to_search = [event] if event else [
            folder.name for folder in self.rumoureval_data_path.iterdir() if folder.is_dir()
        ]
        
        for event_name in events_to_search:
            tweet_ids = self.get_all_tweets_for_event(event_name)
            for tweet_id in tweet_ids:
                info = self.get_tweet_info(tweet_id, include_replies=False)
                if info and search_term_lower in info.get('text', '').lower():
                    results.append({
                        'tweet_id': tweet_id,
                        'event': event_name,
                        'text': info['text'][:100] + '...' if len(info['text']) > 100 else info['text']
                    })
        
        return results
    
    def get_all_source_tweets(self) -> List[Dict[str, Any]]:
        """
        Get all source tweets from all events with basic information
        
        Returns:
            List of dictionaries with tweet info
        """
        all_tweets = []
        
        for event_folder in self.rumoureval_data_path.iterdir():
            if event_folder.is_dir():
                event_name = event_folder.name
                
                for tweet_folder in event_folder.iterdir():
                    if tweet_folder.is_dir():
                        tweet_id = tweet_folder.name
                        source_tweet_path = tweet_folder / "source-tweet" / f"{tweet_id}.json"
                        
                        if source_tweet_path.exists():
                            tweet_data = self._load_json_file(source_tweet_path)
                            if tweet_data:
                                # Count replies
                                replies_folder = tweet_folder / "replies"
                                reply_count = len(list(replies_folder.glob("*.json"))) if replies_folder.exists() else 0
                                
                                tweet_info = {
                                    'tweet_id': tweet_id,
                                    'event': event_name,
                                    'text': tweet_data.get('text', ''),
                                    'user': tweet_data.get('user', {}).get('screen_name', ''),
                                    'created_at': tweet_data.get('created_at', ''),
                                    'reply_count': reply_count
                                }
                                
                                if tweet_id in self.annotations:
                                    tweet_info['annotation'] = self.annotations[tweet_id]
                                
                                all_tweets.append(tweet_info)
        
        return all_tweets


def display_tweet_details(parser: TweetParser, tweet_id: str):
    """Display detailed information about a specific tweet"""
    tweet_info = parser.get_tweet_info(tweet_id, include_replies=True, include_context=True)
    
    if not tweet_info:
        print(f"\n❌ Tweet ID {tweet_id} not found in dataset")
        return
    
    print("\n" + "="*80)
    print("SOURCE TWEET INFORMATION")
    print("="*80)
    print(f"Event: {tweet_info['event']}")
    print(f"Tweet ID: {tweet_info['tweet_id']}")
    print(f"Is Source Tweet: {tweet_info['is_source_tweet']}")
    print(f"Text: {tweet_info['text']}")
    print(f"Created: {tweet_info['created_at']}")
    print(f"User: @{tweet_info['user']['screen_name']} ({tweet_info['user']['name']})")
    print(f"Followers: {tweet_info['user']['followers_count']}")
    
    if 'annotation' in tweet_info:
        print(f"Annotation: {tweet_info['annotation']}")
    
    if 'urls' in tweet_info:
        print(f"\nURLs mentioned: {len(tweet_info['urls'])}")
        for url_info in tweet_info['urls']:
            print(f"  - {url_info['short_url']} -> {url_info['long_url'][:60]}...")
    
    # Display all replies
    if 'replies' in tweet_info and tweet_info['replies']:
        print("\n" + "="*80)
        print(f"REPLIES ({tweet_info['reply_count']} total)")
        print("="*80)
        
        for idx, (reply_id, reply_data) in enumerate(tweet_info['replies'].items(), 1):
            print(f"\n[Reply {idx}/{tweet_info['reply_count']}]")
            print(f"Tweet ID: {reply_id}")
            print(f"User: @{reply_data['user']}")
            print(f"Created: {reply_data['created_at']}")
            if 'annotation' in reply_data:
                print(f"Annotation: {reply_data['annotation'].upper()}")
            print(f"Text: {reply_data['text']}")
            print("-" * 80)
    
    # Show conversation structure
    if 'conversation_tree' in tweet_info:
        print("\n" + "="*80)
        print("CONVERSATION STRUCTURE")
        print("="*80)
        for node in tweet_info['conversation_tree']:
            indent = "  " * node['level']
            annotation = ""
            if node['tweet_id'] in parser.annotations:
                annotation = f" [{parser.annotations[node['tweet_id']]}]"
            print(f"{indent}└─ {node['tweet_id']}{annotation}")
    
    # Context files
    if 'context_files' in tweet_info and tweet_info['context_files']:
        print("\n" + "="*80)
        print("CONTEXT FILES AVAILABLE")
        print("="*80)
        for file_type, files in tweet_info['context_files'].items():
            print(f"{file_type}: {len(files)} file(s)")
            for file in files:
                print(f"  - {file}")


def interactive_menu():
    """Interactive menu to browse and view tweets"""
    parser = TweetParser()
    
    while True:
        print("\n" + "="*80)
        print("RUMOREVAL TWEET BROWSER")
        print("="*80)
        print("1. Browse all tweets by event")
        print("2. View all tweets (list format)")
        print("3. Search tweets by text")
        print("4. Enter specific tweet ID")
        print("5. Exit")
        print("="*80)
        
        choice = input("\nEnter your choice (1-5): ").strip()
        
        if choice == '1':
            browse_by_event(parser)
        elif choice == '2':
            list_all_tweets(parser)
        elif choice == '3':
            search_tweets(parser)
        elif choice == '4':
            tweet_id = input("\nEnter tweet ID: ").strip()
            display_tweet_details(parser, tweet_id)
            input("\nPress Enter to continue...")
        elif choice == '5':
            print("\n👋 Goodbye!")
            break
        else:
            print("\n❌ Invalid choice. Please try again.")


def browse_by_event(parser: TweetParser):
    """Browse tweets organized by event"""
    events = [folder.name for folder in parser.rumoureval_data_path.iterdir() if folder.is_dir()]
    events.sort()
    
    while True:
        print("\n" + "="*80)
        print("SELECT AN EVENT")
        print("="*80)
        for idx, event in enumerate(events, 1):
            tweet_count = len(parser.get_all_tweets_for_event(event))
            print(f"{idx}. {event} ({tweet_count} tweets)")
        print(f"{len(events) + 1}. Back to main menu")
        print("="*80)
        
        choice = input(f"\nEnter your choice (1-{len(events) + 1}): ").strip()
        
        try:
            choice_num = int(choice)
            if choice_num == len(events) + 1:
                break
            elif 1 <= choice_num <= len(events):
                event_name = events[choice_num - 1]
                browse_event_tweets(parser, event_name)
            else:
                print("\n❌ Invalid choice.")
        except ValueError:
            print("\n❌ Please enter a number.")


def browse_event_tweets(parser: TweetParser, event_name: str):
    """Browse tweets within a specific event"""
    tweet_ids = parser.get_all_tweets_for_event(event_name)
    tweets_info = []
    
    print(f"\n⏳ Loading tweets from {event_name}...")
    
    for tweet_id in tweet_ids:
        info = parser.get_tweet_info(tweet_id, include_replies=False)
        if info:
            tweets_info.append(info)
    
    tweets_info.sort(key=lambda x: x['created_at'])
    
    while True:
        print("\n" + "="*80)
        print(f"TWEETS IN: {event_name.upper()}")
        print("="*80)
        
        for idx, tweet in enumerate(tweets_info, 1):
            text_preview = tweet['text'][:60] + "..." if len(tweet['text']) > 60 else tweet['text']
            annotation = f" [{tweet.get('annotation', 'N/A')}]" if 'annotation' in tweet else ""
            print(f"{idx}. @{tweet['user']['screen_name']}: {text_preview}{annotation}")
        
        print(f"{len(tweets_info) + 1}. Back to events")
        print("="*80)
        
        choice = input(f"\nEnter tweet number to view details (1-{len(tweets_info) + 1}): ").strip()
        
        try:
            choice_num = int(choice)
            if choice_num == len(tweets_info) + 1:
                break
            elif 1 <= choice_num <= len(tweets_info):
                selected_tweet = tweets_info[choice_num - 1]
                display_tweet_details(parser, selected_tweet['tweet_id'])
                input("\nPress Enter to continue...")
            else:
                print("\n❌ Invalid choice.")
        except ValueError:
            print("\n❌ Please enter a number.")


def list_all_tweets(parser: TweetParser):
    """List all tweets across all events"""
    print("\n⏳ Loading all tweets...")
    all_tweets = parser.get_all_source_tweets()
    all_tweets.sort(key=lambda x: x['created_at'])
    
    page_size = 20
    current_page = 0
    total_pages = (len(all_tweets) + page_size - 1) // page_size
    
    while True:
        start_idx = current_page * page_size
        end_idx = min(start_idx + page_size, len(all_tweets))
        
        print("\n" + "="*80)
        print(f"ALL TWEETS (Page {current_page + 1}/{total_pages}) - Total: {len(all_tweets)}")
        print("="*80)
        
        for idx, tweet in enumerate(all_tweets[start_idx:end_idx], start_idx + 1):
            text_preview = tweet['text'][:50] + "..." if len(tweet['text']) > 50 else tweet['text']
            annotation = f"[{tweet.get('annotation', 'N/A')}]"
            print(f"{idx}. [{tweet['event']}] @{tweet['user']}: {text_preview} {annotation}")
        
        print("="*80)
        print("Commands: [number] to view tweet | [n]ext page | [p]revious page | [b]ack to menu")
        
        choice = input("\nYour choice: ").strip().lower()
        
        if choice == 'n' and current_page < total_pages - 1:
            current_page += 1
        elif choice == 'p' and current_page > 0:
            current_page -= 1
        elif choice == 'b':
            break
        else:
            try:
                tweet_num = int(choice)
                if 1 <= tweet_num <= len(all_tweets):
                    selected_tweet = all_tweets[tweet_num - 1]
                    display_tweet_details(parser, selected_tweet['tweet_id'])
                    input("\nPress Enter to continue...")
                else:
                    print("\n❌ Invalid tweet number.")
            except ValueError:
                print("\n❌ Invalid command.")


def search_tweets(parser: TweetParser):
    """Search tweets by text content"""
    search_term = input("\nEnter search term: ").strip()
    
    if not search_term:
        print("❌ Search term cannot be empty.")
        return
    
    print(f"\n⏳ Searching for '{search_term}'...")
    results = parser.search_by_text(search_term)
    
    if not results:
        print(f"\n❌ No tweets found containing '{search_term}'")
        input("\nPress Enter to continue...")
        return
    
    print("\n" + "="*80)
    print(f"SEARCH RESULTS: {len(results)} tweets found")
    print("="*80)
    
    for idx, result in enumerate(results, 1):
        print(f"{idx}. [{result['event']}] {result['text']}")
    
    print("="*80)
    
    choice = input(f"\nEnter tweet number to view details (1-{len(results)}) or press Enter to go back: ").strip()
    
    if choice:
        try:
            choice_num = int(choice)
            if 1 <= choice_num <= len(results):
                selected_tweet = results[choice_num - 1]
                display_tweet_details(parser, selected_tweet['tweet_id'])
                input("\nPress Enter to continue...")
            else:
                print("\n❌ Invalid choice.")
        except ValueError:
            print("\n❌ Please enter a number.")


def main():
    """Main function - can run in interactive or example mode"""
    import sys
    
    # Check if running in interactive mode
    if len(sys.argv) > 1 and sys.argv[1] == '--example':
        # Run example mode
        run_example()
    else:
        # Run interactive menu
        interactive_menu()


def run_example():
    """Example usage of the TweetParser (original main function)"""
    parser = TweetParser()
    
    # Example: Get info for a specific tweet
    tweet_id = "552783667052167168"
    
    print(f"Fetching information for tweet ID: {tweet_id}\n")
    display_tweet_details(parser, tweet_id)


if __name__ == "__main__":
    main()

