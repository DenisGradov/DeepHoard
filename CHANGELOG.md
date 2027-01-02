# Що змінилося / Changes

Програма сама показує, що вийшла нова версія, і ставить її лише коли ви натиснете «Оновити».
The program shows when a new version is out and installs it only when you press Update.

<!-- The program reads this file: the points under "## <version>" are shown in the update offer (the first four),
     Ukrainian first, the ones after "### English" in English. Keep each point one short line. -->

## 2.8.1

- FamilySearch тепер просить зачекати вже після кількох десятків кадрів. Програма чекає не менше, ніж він просить, і сама продовжує з того самого кадру.
- Увесь цей час інші плівки FamilySearch теж чекають, а книги з Вікісховища завантажуються далі. Під книгою видно, о котрій спробуємо знову.
- Щоб завантаження йшло далі, програма має бути відкрита, а комп'ютер увімкнений і не в режимі сну. Після сну вона продовжить сама.
- Плівки, які раніше зупинила ця відмова, підуть далі самі. Відповідь FamilySearch слово в слово є в «Журналі».
- Якщо п'ять пауз поспіль не дали жодного кадру, програма зупиняє плівки FamilySearch і пояснює чому. «Продовжити» на одній запускає всі.
- Якщо вхід у FamilySearch застарів, увійдіть знову: плівки підуть далі самі. Обрив інтернету до 10 хвилин плівку більше не зупиняє.
- Паузи між кадрами FamilySearch стали довшими: 5-9 секунд, після відмови ще довші.

### English

- FamilySearch now asks to wait after only a few dozen frames. The program waits at least as long as it asks and goes on by itself from the same frame.
- Meanwhile the other FamilySearch films wait too, and books from Wikimedia Commons keep downloading. Under the book you see when we try again.
- For the download to go on, the program must be open and the computer on and not asleep. After sleep it goes on by itself.
- Films stopped by this refusal before go on by themselves. The answer of FamilySearch, word for word, is in the Log.
- If five waits in a row bring no frame, the program stops the FamilySearch films and says why. Resume on one of them starts them all.
- If the FamilySearch sign-in has expired, sign in again: the films go on by themselves. A break of the internet of up to 10 minutes no longer stops a film.
- The pauses between FamilySearch frames are longer: 5-9 seconds, more after a refusal.

## 2.8

- Плівка FamilySearch із закритими кадрами більше не зупиняється на першому з них: програма пропускає такі кадри й показує їхні номери під книгою.
- Книги з FamilySearch і з Вікісховища тепер завантажуються одночасно, а не одна за одною.
- На відкритій сторінці знахідку обведено червоною рамкою, як на вирізці. Якщо прізвище перенесене на наступний рядок, на вирізці дві рамки.
- Виправлено: на відеокартах з 8 ГБ пошук міг зупинитися на густо списаних сторінках, бо не вистачало відеопам'яті.
- На Mac пошук у довгій книзі більше не займає дедалі більше пам'яті й не сповільнюється.
- ШІ-агент бачить ваші позначки до знахідок і може ставити свої. Таблиця знахідок оновлюється за хвилину після позначки.
- Таблиця знахідок збирається швидше, коли книг і позначок багато.
- Якщо FamilySearch переспрямовує запит на сторонню адресу, у повідомленні про помилку тепер видно, на яку.

### English

- A FamilySearch film with closed frames no longer stops at the first of them: the program skips such frames and shows their numbers under the book.
- Books from FamilySearch and from Wikimedia Commons now download at the same time, not one after another.
- On the opened page the find is in a red box, as on the crop. A surname carried over to the next line has two boxes on the crop.
- Fixed: on graphics cards with 8 GB the search could stop on densely written pages, because the card memory ran out.
- On a Mac the search of a long book no longer takes more and more memory and slows down.
- An AI agent sees your marks on finds and can set its own. The table of finds is updated a minute after a mark.
- The table of finds is made faster when there are many books and marks.
- When FamilySearch redirects a request to an outside address, the error message now shows which one.

## 2.7.6

- Виправлено: коротке прізвище (3-4 літери), яке стоїть двічі в одному рядку, показувалося лише раз. Тепер видно обидва місця.
- Це працює, коли найкращий збіг на сторінці стоїть у тому самому рядку. Повтор в іншому рядку програма ще може не показати.
- Прочитані книги самі не перечитуються: щоб побачити нові знахідки, додайте книгу ще раз.

### English

- Fixed: a short surname (3-4 letters) that stands twice on one line was shown only once. Both places are shown now.
- This works when the best match on the page is on that same line. A repeat on another line may still be left out.
- Books already read are not read again by themselves: to see the new finds, add the book once more.

## 2.7.5

- У таблиці знахідок тепер є ваші нотатки й позначки («підтверджено» або «хибне»), поруч із книгою, прізвищем і сторінкою.
- Знахідка з нотаткою потрапляє в таблицю завжди, навіть слабка. Нотатки, які ви вже написали, теж там будуть.
- Якщо таблиця відкрита в Excel, програма просить її закрити, а не показує стару.

### English

- The table of finds now has your notes and marks (confirmed or false), next to the book, the surname and the page.
- A find with a note always goes into the table, even a weak one. The notes you have already written are there too.
- If the table is open in Excel, the program asks you to close it instead of showing the old one.

## 2.7.4

- Виправлено: якщо прізвище або село стоїть двічі в одному рядку (наприклад, у двох колонках), програма показувала лише одне місце. Тепер показує всі.
- Обмеження «до п'яти знахідок на сторінці» прибрано: видно всі, кожну можна позначити окремо.
- Якщо слово на сторінці точно є, показуються і слабші збіги з ним на тій самій сторінці.
- Прочитані книги самі не перечитуються: нові знахідки будуть у книгах, прочитаних після оновлення.

### English

- Fixed: when a surname or a village stands twice on one line (for example, in two columns), the program showed only one place. It now shows all of them.
- The limit of five finds on a page is gone: all are shown, each can be marked separately.
- When the word is surely on the page, its weaker matches on the same page are shown too.
- Books already read are not read again by themselves: the new finds appear in books read after the update.

## 2.7.3

- Знахідки тепер видно, поки програма ще читає книгу: чекати кінця не треба.
- Якщо зупинити книгу, уже знайдене лишається на екрані й у таблиці знахідок.
- Слабкі збіги, як і раніше, з'являються, коли книгу прочитано до кінця.

### English

- Finds now show while the program is still reading the book: no need to wait for the end.
- If you stop a book, what is already found stays on the screen and in the table of finds.
- Weak matches appear, as before, when the book is read to the end.

## 2.7.2

- Виправлено: прізвища з літерою «ї» (наприклад, Їжак) шукалися лише з «ї». Тепер програма шукає і написання з «и» та «і».
- Прочитані книги самі не перечитуються. Щоб знайти в них таке прізвище, додайте його ще раз з «и»: Ижак.

### English

- Fixed: surnames with the letter ї (for example, Їжак) were searched for only with ї. The program now also searches for the spellings with и and і.
- Books already read are not read again by themselves. To find such a surname in them, add it once more with и: Ижак.

## 2.7.1

- Виправлено: прізвища з літерами «є» та «ґ» (наприклад, Єрмак або Ґудзь) не знаходилися. Тепер програма шукає їх як «е» та «г».
- Прочитані книги самі не перечитуються. Щоб знайти в них таке прізвище, додайте його ще раз із «е» або «г»: Ермак, Гудзь.
- Відеокарти Intel Arc у Windows тепер прискорюють пошук: версію для такої карти можна поставити в налаштуваннях («На чому шукати»).
- Програма сама перевіряє, що швидше, відеокарта чи процесор, і шукає на швидшому. Якщо ви вибрали самі, діє ваш вибір.

### English

- Fixed: surnames with the letters є and ґ (for example, Єрмак or Ґудзь) were not found. The program now searches for them as е and г.
- Books already read are not read again by themselves. To find such a surname in them, add it once more with е or г: Ермак, Гудзь.
- Intel Arc graphics cards on Windows now make the search faster: the version for such a card can be installed in the settings ("Search runs on").
- The program checks which is faster, the graphics card or the processor, and searches on the faster one. If you chose yourself, your choice stays.

## 2.7

- Відеокарти Intel Arc у Windows тепер прискорюють пошук. Поки що перевірено на одному ноутбуці (Arc 140V).
- Якщо програму вже встановлено, версію для Intel Arc можна поставити кнопкою в налаштуваннях («На чому шукати»).
- Програма сама перевіряє, що швидше, відеокарта чи процесор, і шукає на швидшому. Якщо ви вибрали самі, діє ваш вибір.
- Помилки завантаження книг і оновлення в англійському та нідерландському інтерфейсі тепер англійською, а не українською.
- Дякуємо авторові підтримки Intel Arc: Vladyslav Zakharchenko (vzakh).

### English

- Intel Arc graphics cards on Windows now make the search faster. So far tested on one laptop (Arc 140V).
- If the program is already installed, the version for Intel Arc is one button in the settings ("Search runs on").
- The program checks which is faster, the graphics card or the processor, and searches on the faster one. If you chose yourself, your choice stays.
- Errors of book downloads and updates are now in English, not Ukrainian, in the English and Dutch interface.
- Thanks to the author of the Intel Arc support: Vladyslav Zakharchenko (vzakh).

## 2.6.1

- Виправлено: прізвища з літерами «є» та «ґ» (наприклад, Єрмак або Ґудзь) не знаходилися. Тепер програма шукає їх як «е» та «г».
- Прочитані книги самі не перечитуються. Щоб знайти в них таке прізвище, додайте його ще раз із «е» або «г»: Ермак, Гудзь.

### English

- Fixed: surnames with the letters є and ґ (for example, Єрмак or Ґудзь) were not found. The program now searches for them as е and г.
- Books already read are not read again by themselves. To find such a surname in them, add it once more with е or г: Ермак, Гудзь.

## 2.6

- На одній сторінці програма тепер показує до п'яти знахідок одного прізвища, а не одну.
- Кожну з них можна підтвердити або позначити хибною окремо.
- Прочитані книги лишаються як були: нові знахідки з'являться в книгах, які програма прочитає після оновлення.
- На вкладці «Польські й латинські» поки без змін.

### English

- On one page the program now shows up to five finds of one surname, not one.
- Each of them can be confirmed or marked false separately.
- Books already read stay as they were: the new finds appear in books the program reads after the update.
- The Polish and Latin tab is unchanged for now.

## 2.5.1

- Виправлено: на комп'ютерах зі старою відеокартою NVIDIA (наприклад, Quadro M2200) нові книги зупинялися з помилкою. Тепер програма шукає на процесорі, як до версії 2.5.
- Коли програма не може знайти рядки на сторінках, у помилці тепер видно причину.
- На картах із 4 ГБ пам'яті книга дочитується на процесорі ще у двох випадках, коли відеокарті бракує пам'яті.

### English

- Fixed: on computers with an old NVIDIA card (for example, a Quadro M2200) new books stopped with an error. The program now searches on the processor, as it did before version 2.5.
- When the program cannot find the lines on the pages, the error now shows the reason.
- On cards with 4 GB of memory, a book is finished on the processor in two more cases of the card running out of memory.

## 2.5

- Пошук швидший: рядки знаходяться паралельно з роботою відеокарти, перевірка прізвищ на картах NVIDIA йде швидше. Знахідки ті самі.
- Відеокарти NVIDIA з 4 ГБ пам'яті тепер працюють. Якщо пам'яті на такій карті не вистачить, книга дочитається на процесорі.
- На процесорі пошук у кілька разів швидший, якщо процесор старіший; пам'яті при цьому треба приблизно на 1,2 ГБ більше.
- «Усі знахідки» і таблиця знахідок відкриваються значно швидше; поки список завантажується, це видно.
- Довгі рядки більше не зупиняють книгу через брак відеопам'яті, а порожні після заповненого диска сторінки нарізаються знову.
- Дякуємо авторам змін: petro-kiuppier і Vladyslav Zakharchenko (vzakh).

### English

- Faster search: lines are found while the graphics card is already on the next page, and surnames are checked faster on NVIDIA cards. The finds are the same.
- NVIDIA cards with 4 GB of memory now work. If the memory of such a card runs out, the book is finished on the processor.
- On older processors the search without a graphics card is several times faster, but needs about 1.2 GB more memory.
- All finds and the table of finds open much faster, and the page shows that the list is loading.
- Long lines no longer stop a book when the card memory runs out, and pages left empty by a full disk are cut again.
- Thanks to the authors of the changes: petro-kiuppier and Vladyslav Zakharchenko (vzakh).

## 2.4.2

- Виправлено: на деяких комп'ютерах з Windows модель читання не завантажувалась («з'єднання обірвалось», 0 МБ), хоча інтернет працював.
- Якщо завантаження обривається, у подробицях тепер видно причину.

### English

- Fixed: on some Windows computers the reading model did not download ("the connection broke", 0 MB) although the internet worked.
- When a download breaks, the details now show the reason.

## 2.4.1

- Виправлено: кнопка «Встановити» на вкладці «Польські й латинські» працює (була помилка з кодом 2).

### English

- Fixed: the Install button on the Polish and Latin tab works (it stopped with code 2).

## 2.4

- Нова вкладка «Польські й латинські»: пошук прізвищ у книгах, написаних польською або латиною.
- Перевірено у Windows; на Mac з процесором Apple і на Linux ще ні. Окрема кнопка завантажує близько 2,5 ГБ моделей.
- Прізвище впишіть латинкою в чоловічій формі: відмінки й жіночі форми програма додасть сама.
- Цей пошук новий і дає багато хибних знахідок. Перевіряйте кожну на зображенні.
- Пошук у книгах кирилицею не змінився.

### English

- A new tab, Polish and Latin: the search for surnames in books written in Polish or Latin.
- Tested on Windows; not yet on a Mac with an Apple chip or on Linux. A button of its own downloads about 2.5 GB of models.
- Type the surname in Latin letters, in the masculine form: the program adds the case endings and the feminine forms.
- This search is new and gives many false finds. Check every one on the image.
- The search in Cyrillic books has not changed.

## 2.3

- Знахідку можна позначити: «Підтвердити» або «Хибне», додати коротку нотатку і відфільтрувати список.
- Підтверджена знахідка стає «упевнено» і потрапляє в лічильники й таблицю знахідок.
- У перегляді сторінки є стрілки ← і →: зручно дочитати запис на сусідньому аркуші.
- Збережений пошук можна перейменувати (олівець ✎ у лівому меню).
- У налаштуваннях можна вибрати тему: як у системі, світла або темна.

### English

- A find can be marked: Confirm or False, with a short note, and the list can be filtered by the marks.
- A confirmed find becomes "sure" and is counted in the totals and in the table of finds.
- The page view has ← and → arrows: handy for reading a record that continues on the next sheet.
- A saved search can be renamed (the pencil ✎ in the left menu).
- The settings offer a theme: as in the system, light or dark.

## 2.2

- «Новий пошук» зберігає попередній пошук разом із книгами в лівому меню: до нього можна повернутися одним натиском.
- У кожного пошуку свої прізвища, свої книги і свої знахідки; одна книга може бути в кількох пошуках.
- Перехід між пошуками нічого не зупиняє: черга спільна, книги дочитуються самі.
- Збережений пошук можна видалити разом із книгами, яких немає в інших пошуках.

### English

- New search saves the previous search with its books in the left menu: one press brings it back.
- Every search has its own surnames, books and finds; one book can be in several searches.
- Switching between searches stops nothing: the queue is shared, the books are read to the end.
- A saved search can be deleted with the books that are in no other search.

## 2.1.1

- Виправлено: плівки FamilySearch знову завантажуються (була «помилка 302» на кожному кадрі).

### English

- Fixed: FamilySearch films download again (every frame failed with "error 302").

## 2.1

- Прізвище можна вимкнути для окремої книги: кнопка «⋯» у рядку книги.
- Нове прізвище: ви обираєте, чи шукати його і в уже прочитаних книгах.
- «Новий пошук»: інші прізвища в інших книгах, попередні знахідки лишаються.
- Історія кожної книги: коли і за якими прізвищами її читали.
- «Перевірити папки»: нові книги в папках, які ви вже додавали, одним натиском; прочитане не перечитується.
- Скани однієї книги можна видалити окремо.
- Програма показує версію, сама повідомляє про нову й оновлюється кнопкою.
- Вкладка «Подяки».
- Агентам (MCP): skip_surnames, hold_surnames, rerun_finished у set_surnames.

### English

- A surname can be switched off for a single book: the "⋯" button in the line of the book.
- A new surname: you choose whether the books already read are searched for it too.
- New search: other surnames in other books, the earlier finds stay.
- The history of every book: when and for which surnames it was read.
- Check folders: new books in the folders you added before, with one press; nothing read is read again.
- The scans of a single book can be deleted.
- The program shows its version, tells you about a new one and updates with one button.
- A Thanks tab.
- For agents (MCP): skip_surnames, hold_surnames, rerun_finished in set_surnames.

## 2.0

- Програма з вікном, яку ставить будь-хто: встановлення однією командою, книги з папки, Вікісховища і FamilySearch.

### English

- The desktop app anyone can install: one-command install, books from a folder, Wikimedia Commons and FamilySearch.
