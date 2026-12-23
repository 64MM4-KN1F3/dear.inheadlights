---
title: Tealdeer
publishDate: 2026-12-23
tags: ["Tech"]
---

TLDR; Tealdeer is a smokin-fast replacement for the (li|u)nix command line util 'tldr'. Check it here: https://github.com/tealdeer-rs/tealdeer

I love `tldr` on the command, it very much help an 'approaching-old-head' person like me. Yes, an in-command-line AI suggestion thingamy (like that zsh thing [I tinkered with a little while back](https://dear.inheadlights.com/b/zsh-llm-suggestions/)) is great, but I personally need my own 'reinforcement learning', and `tldr` does seem to help to cram new command line formulations into my brain.

If you're coming in cold here, think of `tldr` as a concise, community-maintained alternative to googling a terminal command, or opening up pandora's box by putting `man` in front of it.

Eg. I often forget the syntax for creating a symlink with `ln`:
```shell
me@computer ~ > tldr ln

  Create links to files and directories.
  More information: <https://www.gnu.org/software/coreutils/manual/html_node/ln-invocation.html>.

  Create a symbolic link to a file or directory:

      ln [-s|--symbolic] /path/to/file_or_directory path/to/symlink

  Create a symbolic link relative to where the link is located:

      ln [-s|--symbolic] path/to/file_or_directory path/to/symlink

  Overwrite an existing symbolic link to point to a different file:

      ln [-sf|--symbolic --force] /path/to/new_file path/to/symlink

  Create a hard link to a file:

      ln /path/to/file path/to/hardlink
```

Super-helpful!

I'm almost always forgetting the ordering. "Ah, yes, yes, the target comes first, then the instantiation of the link!"... Perhaps this is a safe convention in unix/linux-land, but there is always the occasional exception... 🤷‍♂️

The only thing I never loved about `tldr` was that it always seemed a little bit less-than-immediate. From my very brief testing of this Rust imlementation of tldr, that gripe may be solved.

I'll be interested to see how it fairs on MacOS-flavour Unix when I get a moment.

An FYI - Tealdeer does use 'tldr' as it's command name, so it's probably worth uninstalling your existing 'tldr' version prior to running `apt/brew/whatever install tealdeer`

Tealdeer @ https://github.com/tealdeer-rs/tealdeer

# [🩵🦌](https://youtu.be/iZZaYkOG1Zk)