# DeepHoard on a rented server

[Українською](server.uk.md)

This is not a recommendation but my own experience: I rented a server with graphics cards at RunPod and ran about
6,000 books (2.6 million lines) through it. Below is what I took, what it cost and where I stumbled. Prices, button
names and the set of cards change at such services, so check everything against what you see yourself and decide at
your own discretion. The rent is your money, and the service does not give it back when a server stood idle.

My run used the same models as the program, but through my own scripts and not through the program window. The
installation steps below are those of an ordinary Linux server without a screen. If a step goes wrong, write in
[Issues](https://github.com/DenisGradov/DeepHoard/issues).

## Do you need a server

A server makes sense when there are many books (hundreds and thousands) and your own computer has no NVIDIA card or
is needed for other things. For a few dozen books it is cheaper to leave your own computer working overnight: the
program searches on the processor too, only slower.

An ordinary VPS without a graphics card does not help: it is no faster than a laptop.

## Which server to take

**Graphics card.** NVIDIA with 8 GB of memory or more. The program is content with 6 GB, so an expensive card with
48 or 80 GB speeds nothing up: you only pay more. The program with the window works on one card, so two are of no
use. A sensible choice: a mid-range card with 16-24 GB.

**Processor.** It matters no less than the card. In my run the speed was limited by the processor: the cards were
not fully loaded, because the processor could not prepare pages for them fast enough. Take 8 cores (vCPU) or more. A
server with a strong card and 4 cores works worse than one with a simpler card and 8-16 cores. On a very expensive
A100 card with a weak processor I once got only about 3 pages a second.

**Memory.** 16 GB or more. Less than 8 GB is not enough for the program.

**Disk.** 12 GB for the program and the models, plus the books: about 1 MB a page, so about 0.5 GB for a book of 500
pages. For a hundred books take 80-100 GB. RunPod has two disks, and the difference matters:

- the container disk is wiped every time the server is stopped;
- the volume (the folder `/workspace`) is kept until you delete the server, but you pay for it while the server is
  stopped too.

So the program has to be installed in `/workspace` (shown below).

**What I had:** two RTX PRO 4500 cards with 32 GB each, 32 cores, 188 GB of memory, a 250 GB volume, 1.48 $ an hour.
In 42 hours about 63 $ went, and about 5,950 books passed in that time. That was with scripts that ran five streams
on each card; the program with the window on one card is several times slower. So run one book first, see how long
it took, and work out what your whole list will cost.

## What to look at when choosing

- **Availability.** Next to each card the service shows whether there are free ones (High, Medium, Low,
  Unavailable). Cheap and popular cards are often taken, so you cannot take any card at any time. If the one you
  want is not there, take its neighbour by price or come back later.
- **A stopped server may not start again at once.** While it stands, somebody else can take its card. Do not count
  on stopping for the night and going on the same minute in the morning.
- **Kind of rent.** Take the ordinary one (On-Demand). The cheaper "interruptible" one (Spot) means the server can be
  taken away in the middle of the work.
- **Number of cores and memory.** They are written in small print under the name of the card, and the same card
  comes with different ones.
- **Balance.** Money is paid in advance. When it runs out, the service stops the server by itself and may soon wipe
  the volume too. Take your finds home before the balance reaches zero.

## Step by step

1. **Register and top up the balance.** 10 $ is enough for a trial.

2. **Make an SSH key on your computer.** It is a file by which the server knows you, in place of a password. In the
   terminal (on Windows: PowerShell) run this and press Enter three times:

   ```
   ssh-keygen -t ed25519
   ```

   The program says where it saved the file that ends in `.pub`. Open it in a text editor, copy the whole line and
   paste it in the settings of the service (RunPod: Settings, SSH Public Keys).

3. **Create the server** (RunPod calls it a Pod). Choose the card, a template with Ubuntu and PyTorch, the size of
   the volume (Volume Disk) for your books, and check that port 22 (SSH) is open. Before you press Deploy, look at
   the price per hour.

4. **Connect.** On the page of the server press Connect and copy the line "SSH over exposed TCP". It looks like
   `ssh root@1.2.3.4 -p 12345 -i ~/.ssh/id_ed25519`. Add `-L 8770:localhost:8770` to it and run it in your terminal:

   ```
   ssh root@1.2.3.4 -p 12345 -i ~/.ssh/id_ed25519 -L 8770:localhost:8770
   ```

   The addition is what lets the program window open in your browser.

5. **Start tmux.** Without it the program stops as soon as the connection drops or you close the terminal:

   ```
   tmux new -s dh
   ```

   If the server answers that there is no such command: `apt update && apt install -y tmux curl`.

6. **Install the program on the volume:**

   ```
   curl -fsSL https://raw.githubusercontent.com/DenisGradov/DeepHoard/main/install.sh | DEEPHOARD_DIR=/workspace/DeepHoard sh
   ```

7. **Start it:**

   ```
   /workspace/DeepHoard/start.sh
   ```

   The program prints an address that begins with `http://localhost:8770/`. Copy it into your browser. The address
   holds an access key: do not show it to anyone.

8. **Press "Install" in the window.** On a server the models (about 8 GB) download in a few minutes.

9. **Add the books.** "Add books", "Wikimedia Commons", paste the links (there can be several, each on its own
   line). The server downloads the books by itself, much faster than you would upload them from your computer. Make
   the list of links at home beforehand, so as not to pay for the hours you spend looking for them.

10. **Start the search and look through the finds** in the same window. You can close the terminal: the program goes
    on working. To come back, run the command of step 4 and open the same address. To see the terminal of the
    program: `tmux attach -t dh`.

11. **Take the finds home.** The pages with finds are easiest to look through in the window while the server works:
    the ones you need can be saved from there. Everything the program found lies on the server in the folder
    `/workspace/DeepHoard/output`. Before copying, see how much it weighs (`du -sh /workspace/DeepHoard/output`):
    with the pages of the books it can be tens of gigabytes. To copy the folder to your computer (run the command at
    home, not on the server):

    ```
    scp -r -P 12345 -i ~/.ssh/id_ed25519 root@1.2.3.4:/workspace/DeepHoard/output ./deephoard-output
    ```

12. **Finish.** The service has two different buttons:

    - stop (Stop): you no longer pay for the card, but you pay for the volume. A stopped server I forgot about took
      about 2 $ a day;
    - delete (Terminate): everything is wiped and the payment ends.

    After a stop the service gives a new address and port, and everything that lay outside `/workspace` is gone.
    Once the finds are with you, it is better to delete the server.

## What I would not do

- **I would not download FamilySearch films on the server.** After a while FamilySearch began to refuse my server
  (error 403). Besides, for that you have to put the sign-in to your account on somebody else's machine. It is safer
  to search FamilySearch films at home and give the server books from Wikimedia Commons.
- **I would not run several servers on the same books.** Wikimedia Commons limits how much can be downloaded from
  one address. The program keeps to these limits, and there is no need to get around them.
- **I would not leave the server unattended for days.** Look in every few hours and check that the search is going
  and not standing: idle time costs the same.
