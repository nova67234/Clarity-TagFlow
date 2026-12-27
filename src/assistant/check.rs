//! The read-back: before a prompt the work assistant wrote becomes a
//! picture, the assistant reads it again beside what the user asked for —
//! and puts right what isn't as asked.
//!
//! A small model that takes "wearing a red hat" out of a prompt easily leaves
//! "the hat sits on its head" two sentences on, and the picture has a hat. So
//! it's asked, of the finished prompt alone (none of the chat, nor of who it
//! plays, to distract it), three things: what must be gone, what must be
//! there, and which words of the prompt go against that. The first two are
//! then looked for in the prompt here, word by word, whatever the model
//! thinks it says. What's found goes back to it to be fixed, and the fixed
//! prompt is read again — [`MAX_FIXES`] times at most.
//!
//! What must be gone and has a part of its sentence to itself (", and a clay
//! pot stands on the right") is cut here ([`cut`]). Other sentences go back
//! to the model one at a time: asked for the whole prompt again, a small one
//! puts "vapor" for "steam" and then "steam" for "vapor".
//!
//! What it takes to ask the model is in `LlmState::check_prompt` (llm.rs).

use super::GENERATE_TAG;

/// How often a prompt is put back to be fixed before it's used as it is.
const MAX_FIXES: u8 = 3;

pub const ACK: &str = "Understood. Send me the prompt.";

/// What the reading is, pinned before each question.
pub fn brief() -> String {
    format!(
        "You check prompts for an image model before the picture is made. I tell you what I asked for and the prompt \
         that was written for it; the image model draws everything the prompt mentions, wherever it is mentioned.\n\n\
         When I say READ, answer with exactly these four lines and nothing else:\n\
         GONE: what I asked not to have in the picture, one or two words each, with commas between them: every name the \
         prompts have for it, its parts, and what it stands in, hangs on or leaves behind (remove the flowers: flowers, \
         petals, vase; he shouldnt have a sword: sword, blade, hilt). Only what must be gone completely. If there is no such thing: none\n\
         THERE: what I asked to have in the picture, one to three words each, with commas between them. If there is no \
         such thing: none\n\
         WRONG: the words of the new prompt that go against what I asked, copied exactly — also a leftover of something \
         that must be gone. If all of it is right: none\n\
         PICTURE: yes, if I asked for a picture to be made, changed or made again, said what should be in it, or \
         complained about something in it. no, if I only asked or said something about it (whether you like it, what it \
         shows, thanks) or talked of something else (my day, my lost phone)\n\n\
         Examples:\n\
         I asked: \"take the umbrella away\". New prompt: \"A man walks through the rain in a grey coat. Drops run off \
         the edge of the umbrella.\"\n\
         GONE: umbrella, handle\nTHERE: none\nWRONG: Drops run off the edge of the umbrella\nPICTURE: yes\n\
         I asked: \"he should look at the sea, not at me\". New prompt: \"An old sailor stands on a pier, his eyes on \
         the sea.\"\n\
         GONE: looking at the camera\nTHERE: eyes on the sea\nWRONG: none\nPICTURE: yes\n\
         I asked: \"make the car green\". New prompt: \"A blue car is parked by a wall.\"\n\
         GONE: blue car\nTHERE: green car\nWRONG: A blue car\nPICTURE: yes\n\
         I asked: \"which part do you like best?\". New prompt: \"A lighthouse in a storm.\"\n\
         GONE: none\nTHERE: none\nWRONG: none\nPICTURE: no\n\n\
         When I say SENTENCE, answer with that one sentence of the prompt, written as if the thing had never been in the \
         picture: not its name, no other word for it, nothing it does and nothing said of it. The rest stays word for \
         word. If the sentence is about nothing else, answer NOTHING. Examples:\n\
         SENTENCE without umbrella: \"The rain falls hard and the umbrella gleams under a street lamp\"\n\
         The rain falls hard under a street lamp\n\
         SENTENCE without dog: \"A small brown dog sleeps on the rug\"\n\
         NOTHING\n\n\
         When I say FIX, answer with one line: `{GENERATE_TAG}` and the whole prompt, put right. Change only what has to \
         change and keep every other word. Write what is there, never \"no\", \"without\" or \"not\"."
    )
}

/// What is wrong with a prompt.
#[derive(Clone, Debug, PartialEq)]
enum Problem {
    /// These must be gone, and are still in this sentence (or tag).
    Left { what: Vec<String>, sentence: String },
    /// This must be there, and nothing in the prompt says so.
    Missing(String),
    /// The model's own finding: these words go against what was asked.
    Against(String),
    /// These words say what is not there ("holding no weapon").
    SaysNot(String),
}

/// A prompt being read back.
#[derive(Clone, Debug)]
pub struct Check {
    /// What the user asked for, and what they said before that.
    asked: String,
    before: Vec<String>,
    /// The prompt the selected picture was made with.
    old: Option<String>,
    prompt: String,
    /// It's tags with commas between them, not sentences.
    tags: bool,
    /// To be fixed now (else: to be read).
    problems: Vec<Problem>,
    /// What must be gone, and what must be there, as it was last read.
    gone: Vec<String>,
    there: Vec<String>,
    /// The sentence it wrote again still has what must be gone: told so, once.
    again: bool,
    fixes: u8,
    changed: bool,
    unasked: bool,
}

impl Check {
    pub fn new(asked: String, before: Vec<String>, old: Option<String>, prompt: String, tags: bool) -> Check {
        let (problems, gone, there) = Default::default();
        Check { asked, before, old, prompt, tags, problems, gone, there, again: false, fixes: 0, changed: false, unasked: false }
    }

    /// The prompt as it is now.
    pub fn prompt(&self) -> &str {
        &self.prompt
    }

    /// Something in it was put right.
    pub fn changed(&self) -> bool {
        self.changed
    }

    /// Nobody asked for a picture: asked what it thinks of one, the model now
    /// and then says so and makes it again.
    pub fn unasked(&self) -> bool {
        self.unasked
    }

    /// It's being fixed, not read.
    pub fn fixing(&self) -> bool {
        !self.problems.is_empty()
    }

    /// How freely it may word its answer: read as it stands, not made up —
    /// but asked the same twice, it should say something else.
    pub fn temperature(&self) -> f32 {
        if self.again { 0.8 } else { 0.1 }
    }

    /// What to ask the model next.
    pub fn question(&self) -> String {
        if let Some(Problem::Left { what, sentence }) = self.problems.first() {
            let again = if self.again { "That still had it, or wasn't the sentence. Leave the thing out altogether.\n\n" } else { "" };
            return format!("{again}SENTENCE without {}: \"{sentence}\"", what.join(", "));
        }
        let mut q = String::new();
        if let Some(old) = &self.old {
            q.push_str(&format!("The picture I have was made with this prompt: \"{old}\"\n\n"));
        }
        if !self.before.is_empty() {
            let said: Vec<String> = self.before.iter().map(|said| format!("\"{said}\"")).collect();
            q.push_str(&format!("Earlier I said: {}\n\n", said.join(", then ")));
        }
        q.push_str(&format!("I asked: \"{}\"\n\nNew prompt: \"{}\"\n\n", self.asked, self.prompt));
        if self.problems.is_empty() {
            q.push_str("READ");
            return q;
        }
        q.push_str("This isn't right yet:\n");
        for problem in &self.problems {
            q.push_str(&match problem {
                Problem::Left { .. } => String::new(),
                Problem::Missing(what) => format!("- I can't find this in it: {what}\n"),
                Problem::Against(words) => format!("- \"{words}\" goes against what I asked\n"),
                Problem::SaysNot(words) => {
                    format!("- \"{words}\": naming it can make the image model draw it. Say what is there instead, or leave it out\n")
                }
            });
        }
        q.push_str("\nFIX (leave alone what does say what I asked for, in other words)");
        q
    }

    /// The model answered the question. True: the prompt is as it should be,
    /// or as good as it gets — nothing more to ask.
    pub fn answered(&mut self, answer: &str) -> bool {
        if self.problems.is_empty() {
            // (Something that must be gone, or be there, was asked for —
            // whatever it says of the picture. After a fix it's settled.)
            self.unasked = !self.changed
                && line(answer, "PICTURE:").to_lowercase().starts_with("no")
                && items(answer, "GONE:").is_empty()
                && items(answer, "THERE:").is_empty();
            if self.unasked {
                return true;
            }
            (self.gone, self.there) = (items(answer, "GONE:"), items(answer, "THERE:"));
            if self.tags {
                self.drop_tags();
            }
            self.problems = self.read(answer);
            if self.cut_out() {
                self.problems = self.read(answer);
                if self.problems.is_empty() && self.fixes < MAX_FIXES {
                    self.fixes += 1;
                    return false;
                }
            }
            return self.problems.is_empty() || self.fixes >= MAX_FIXES;
        }
        if let Some(Problem::Left { sentence, .. }) = self.problems.first() {
            let sentence = sentence.clone();
            if self.mend(&sentence, answer) {
                self.problems.remove(0);
            }
            if matches!(self.problems.first(), Some(Problem::Left { .. })) {
                return false;
            }
            // (Whatever else was wrong shows when it's read again.)
            self.problems.clear();
            self.fixes += 1;
            return false;
        }
        self.problems.clear();
        self.fixes += 1;
        // (Half of it, or a remark in its place, is no prompt; the same again:
        // it thinks it's right.)
        let words = |text: &str| text.split_whitespace().count();
        let fixed = super::extract(&mut answer.to_string()).generate;
        let Some(fixed) = fixed.filter(|fixed| words(fixed) * 2 >= words(&self.prompt) && !same(fixed, &self.prompt)) else {
            return true;
        };
        // (Nor one with what was taken out back in it.)
        let left = |prompt: &str| parts(prompt, self.tags).iter().filter(|part| !self.still_in(part).is_empty()).count();
        if left(&fixed) > left(&self.prompt) {
            return true;
        }
        self.prompt = fixed;
        self.changed = true;
        false
    }

    /// Take what must be gone out of the sentences where it has a part to
    /// itself, and enough of the sentence is about something else. True:
    /// something was.
    fn cut_out(&mut self) -> bool {
        let mut any = false;
        for problem in self.problems.clone() {
            let Problem::Left { sentence, .. } = problem else { continue };
            // (Never what the picture is of.)
            if self.prompt.trim_start().starts_with(&sentence) {
                continue;
            }
            let count = |text: &str| text.split_whitespace().count();
            let new = cut(&sentence, &JOINTS[..4], |part| !self.still_in(part).is_empty());
            if let Some(new) = new.filter(|new| count(new) * 5 >= count(&sentence) * 2) {
                self.replace(&sentence, &new);
                any = true;
            }
        }
        any
    }

    /// Put `new` in the prompt in place of `sentence` (nothing: with what
    /// ends it).
    fn replace(&mut self, sentence: &str, new: &str) {
        let Some(at) = self.prompt.find(sentence) else { return };
        let (before, after) = (&self.prompt[..at], &self.prompt[at + sentence.len()..]);
        self.prompt = if new.is_empty() {
            let after = after.trim_start_matches(['.', ';', '!', '?']).trim_start();
            format!("{before}{after}").trim().to_string()
        } else {
            format!("{before}{new}{after}")
        };
        self.changed = true;
    }

    /// Put the sentence the model wrote again (`answer`) in the prompt, in
    /// place of `sentence`. False: what must be gone is still in it, and it's
    /// to be asked once more — after that it's cut here.
    fn mend(&mut self, sentence: &str, answer: &str) -> bool {
        let words = |text: &str| plain(text).split_whitespace().map(str::to_string).collect::<Vec<String>>();
        let new = answer.lines().map(|line| line.trim().trim_matches(['"', '“', '”', '`', '*', ' '])).find(|line| !line.is_empty());
        let new = new.unwrap_or_default().trim_end_matches(['.', ' ', '"', '”']).to_string();
        // (What the picture is of isn't in the way as a whole.)
        let first = self.prompt.trim_start().starts_with(sentence);
        let new = if new.eq_ignore_ascii_case("nothing") {
            (!first).then(String::new)
        } else {
            // (A remark isn't the sentence: that has mostly the same words.)
            let (now, was) = (words(&new), words(sentence));
            let fine = !now.is_empty()
                && now.len() <= was.len() + 6
                && now.iter().filter(|word| was.contains(word)).count() * 2 >= now.len()
                && self.still_in(&new).is_empty()
                && super::says_not(&new).is_none();
            fine.then_some(new)
        };
        let new = match new {
            Some(new) => Some(new),
            None if !self.again => {
                self.again = true;
                return false;
            }
            None if !first => Some(String::new()),
            None => cut(sentence, &JOINTS, |part| !self.still_in(part).is_empty()),
        };
        self.again = false;
        // (None: nothing it could be cut from. Better a word too many than no
        // picture of anything.)
        if let Some(new) = new {
            self.replace(sentence, &new);
        }
        true
    }

    /// Tags that must be gone are taken out as they are: no sentence to mend.
    fn drop_tags(&mut self) {
        let all = parts(&self.prompt, true);
        let kept: Vec<String> = all.iter().filter(|tag| self.still_in(tag).is_empty()).cloned().collect();
        if kept.len() < all.len() && !kept.is_empty() {
            self.prompt = kept.join(", ");
            self.changed = true;
        }
    }

    /// What of the things that must be gone `text` still has.
    fn still_in(&self, text: &str) -> Vec<String> {
        let wanted: Vec<String> = self.there.iter().flat_map(|item| stems(item)).collect();
        let has = stems(text);
        let is_in = |what: &&String| {
            // (Wanted as well: "a blue hat, not a red one" — the model's
            // muddle, or two things of one name.)
            let words = stems(what);
            if words.is_empty() || words.iter().all(|word| wanted.contains(word)) {
                return false;
            }
            // "Red hat", with nothing wanted for it: any hat. "Orange sky",
            // when night is wanted: not the night sky. "Looking at the
            // camera": those words together, for "low camera angle" isn't it.
            let thing = words.last().filter(|_| words.len() <= 2 && wanted.is_empty() && !is_doing(what));
            thing.map_or_else(|| words.iter().all(|word| has.contains(word)), |thing| has.contains(thing))
        };
        self.gone.iter().filter(is_in).cloned().collect()
    }

    /// What a READ answer finds wrong with the prompt: what the model says,
    /// and what looking for its words in the prompt says.
    fn read(&self, answer: &str) -> Vec<Problem> {
        let left = |sentence: String| {
            let what = self.still_in(&sentence);
            (!what.is_empty()).then_some(Problem::Left { what, sentence })
        };
        let mut found: Vec<Problem> = parts(&self.prompt, self.tags).into_iter().filter_map(left).collect();
        let all = stems(&self.prompt);
        let missing = |what: &&String| {
            let words = stems(what);
            !words.is_empty() && !words.iter().any(|word| all.contains(word))
        };
        found.extend(self.there.iter().filter(missing).cloned().map(Problem::Missing));
        // Its own finding counts when those words are in the prompt (it
        // quotes the old one now and then).
        let quote = line(answer, "WRONG:");
        let quote = quote.trim_matches(['"', '“', '”', '.', '`', ' ']);
        let inside = |text: &str, words: &str| {
            let (text, words) = (plain(text), plain(words));
            !words.trim().is_empty() && text.contains(&words)
        };
        let known = |p: &Problem| matches!(p, Problem::Left { sentence, .. } if inside(sentence, quote));
        if !quote.eq_ignore_ascii_case("none") && inside(&self.prompt, quote) && !found.iter().any(known) {
            found.push(Problem::Against(quote.to_string()));
        }
        // (Tags have tags for it, "no humans".)
        if let Some(words) = super::says_not(&self.prompt).filter(|_| !self.tags && found.is_empty()) {
            found.push(Problem::SaysNot(words));
        }
        found
    }
}

/// What a READ answer has on its `tag` line.
fn line(answer: &str, tag: &str) -> String {
    let of = |line: &str| {
        let line = line.trim().trim_matches(['*', '`', '-', ' ']);
        let start = line.get(..tag.len()).filter(|start| start.eq_ignore_ascii_case(tag))?;
        Some(line[start.len()..].trim().trim_start_matches(['*', ' ']).to_string())
    };
    answer.lines().find_map(of).unwrap_or_default()
}

/// The things a READ answer lists on its `tag` line.
fn items(answer: &str, tag: &str) -> Vec<String> {
    let clean = |item: &str| item.trim().trim_matches(['"', '“', '”', '.', '\'', '`']).trim().to_string();
    let none = |item: &String| item.is_empty() || item.eq_ignore_ascii_case("none") || item.eq_ignore_ascii_case("nothing");
    line(answer, tag).split([',', ';']).map(clean).filter(|item| !none(item)).collect()
}

/// The prompt's sentences, without what ends them — or its tags.
fn parts(prompt: &str, tags: bool) -> Vec<String> {
    let mut parts = Vec::new();
    let mut start = 0;
    for (at, ch) in prompt.char_indices() {
        // (Not the point in "f/1.8".)
        let ends = if tags {
            ch == ','
        } else {
            matches!(ch, '.' | ';' | '!' | '?') && prompt[at + 1..].chars().next().is_none_or(char::is_whitespace)
        };
        if ends {
            parts.push(&prompt[start..at]);
            start = at + 1;
        }
    }
    parts.push(&prompt[start..]);
    parts.into_iter().map(|part| part.trim().to_string()).filter(|part| !part.is_empty()).collect()
}

/// What joins the parts of a sentence. (The last joins no clause of its own:
/// "a knight with a red cape stands in a courtyard".)
const JOINTS: [&str; 5] = [", and ", ", ", " and ", " while ", " with "];

/// `sentence` without those of its parts that are `bad` ("…, and a clay pot
/// stands on the right"), but for the background they're in front of. None:
/// it begins with one, so that's what it is about.
fn cut(sentence: &str, joints: &[&'static str], bad: impl Fn(&str) -> bool) -> Option<String> {
    let mut kept = String::new();
    let mut rest = sentence;
    let mut joint = "";
    loop {
        let next = joints.iter().filter_map(|j| rest.find(j).map(|at| (at, *j))).min_by_key(|(at, j)| (*at, usize::MAX - j.len()));
        let part = next.map_or(rest, |(at, _)| &rest[..at]);
        if !bad(part) {
            kept.push_str(joint);
            kept.push_str(part);
        } else if joint.is_empty() {
            return None;
        } else if let Some(at) = part.find(" against ").filter(|&at| !bad(&part[at..])) {
            kept.push_str(&part[at..]);
        }
        let Some((at, j)) = next else { break };
        (rest, joint) = (&rest[at + j.len()..], j);
    }
    Some(kept)
}

/// `text` as its words alone, with a space round each.
fn plain(text: &str) -> String {
    let words: Vec<String> =
        text.split(|c: char| !c.is_alphanumeric()).filter(|word| !word.is_empty()).map(str::to_lowercase).collect();
    format!(" {} ", words.join(" "))
}

fn same(a: &str, b: &str) -> bool {
    plain(a) == plain(b)
}

/// "looking at the camera", not "red hat".
fn is_doing(what: &str) -> bool {
    what.split_whitespace().next().is_some_and(|word| word.len() > 5 && word.to_lowercase().ends_with("ing"))
}

/// The words of `text` that mean something, each as what its forms have in
/// common: "steam" for steaming, "kneel" for kneels.
fn stems(text: &str) -> Vec<String> {
    const SMALL: [&str; 40] = [
        "a", "an", "the", "of", "in", "on", "at", "to", "with", "and", "or", "for", "by", "from", "his", "her", "its", "their",
        "my", "your", "me", "you", "it", "he", "she", "they", "this", "that", "is", "are", "be", "being", "any", "some", "all",
        "no", "not", "without", "into", "s",
    ];
    plain(text).split_whitespace().filter(|word| !SMALL.contains(word)).map(stem).collect()
}

fn stem(word: &str) -> String {
    let mut stem = word;
    for end in ["ing", "ed", "es", "s"] {
        if let Some(rest) = stem.strip_suffix(end).filter(|rest| rest.chars().count() >= 3) {
            stem = rest;
            break;
        }
    }
    let stem = stem.strip_suffix('e').filter(|rest| rest.chars().count() >= 3).unwrap_or(stem);
    // "running" is run.
    let mut chars: Vec<char> = stem.chars().collect();
    if chars.len() > 3 && chars[chars.len() - 1] == chars[chars.len() - 2] {
        chars.pop();
    }
    chars.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const MUG: &str = "A red ceramic mug full of coffee stands on an oak table. Soft window light comes from the right and the \
                       steam curls upward against a dark background. A close-up still life photograph.";

    fn check(asked: &str, prompt: &str) -> Check {
        Check::new(asked.into(), Vec::new(), None, prompt.into(), false)
    }

    /// The case it's for: the model says all is right, and the word that must
    /// be gone is still there. Fixed, it's read again, and done.
    #[test]
    fn a_leftover_is_found_whatever_the_model_says() {
        let mut c = check("no steam please", MUG);
        assert!(c.question().contains("I asked: \"no steam please\"") && c.question().ends_with("READ"));
        // Taken out at once, and the rest stays word for word.
        assert!(!c.answered("GONE: steam\nTHERE: none\nWRONG: none") && !c.fixing() && c.changed());
        assert_eq!(c.prompt(), MUG.replace(" and the steam curls upward", ""));
        assert!(c.question().ends_with("READ"), "the fixed one is read too");
        assert!(c.answered("GONE: steam\nTHERE: none\nWRONG: none"));
    }

    /// One that is right goes through after one reading, as it was.
    #[test]
    fn a_right_prompt_is_read_once() {
        let mut c = check("the mug has to be red", MUG);
        assert!(c.answered("GONE: blue mug\nTHERE: red mug\nWRONG: none"), "{:?}", c.problems);
        assert!(!c.changed() && c.prompt() == MUG);
        // Whatever else the model says instead changes nothing.
        for odd in ["", "It looks right to me.", "GONE: none\nTHERE: none\nWRONG: \"a blue ceramic mug\""] {
            assert!(check("the mug has to be red", MUG).answered(odd), "{odd:?}");
        }
    }

    #[test]
    fn what_counts_as_there_or_gone() {
        let problems = |prompt: &str, answer: &str| {
            let mut c = check("x", prompt);
            c.answered(answer);
            c.problems.len()
        };
        // In another form, and only as a word of its own.
        assert_eq!(problems("Steaming coffee in a mug", "GONE: steam"), 1);
        assert_eq!(problems("That mug by the window", "GONE: hat"), 0);
        // Any hat, or only the red one when a blue one is wanted.
        assert_eq!(problems("A cat. The hat sits on its head", "GONE: red hat"), 1);
        assert_eq!(problems("A cat in a blue hat", "GONE: red hat\nTHERE: blue hat"), 0);
        assert_eq!(problems("A cat in a red hat", "GONE: red hat\nTHERE: blue hat"), 1);
        // Not every sky, when it's to be night.
        assert_eq!(problems("Sand under a night sky", "GONE: orange sky\nTHERE: night"), 0);
        assert_eq!(problems("Night. The sand reflects the orange sky", "GONE: orange sky\nTHERE: night"), 1);
        // The camera it's shot with isn't who she looks at.
        assert_eq!(problems("A low camera angle. Her eyes are on the book", "GONE: looking at the camera"), 0);
        assert_eq!(problems("She looks straight at the camera", "GONE: looking at the camera"), 1);
        // Wanted, and said in one of its forms — or not at all.
        assert_eq!(problems("A knight kneels", "THERE: kneeling"), 0);
        assert_eq!(problems("A knight stands", "THERE: kneeling"), 1);
        // The model's own finding, when it's in the prompt; once, if it's the same.
        assert_eq!(problems("She smiles at us", "**WRONG:** \"smiles at us.\""), 1);
        assert_eq!(problems("The steam rises", "GONE: steam\nWRONG: The steam rises"), 1);
    }

    /// "What do you think of it?", answered with a prompt: nobody asked for a
    /// picture. With something to be gone or there, somebody did.
    #[test]
    fn a_picture_nobody_asked_for() {
        let of = |answer: &str| {
            let mut c = check("what do you think of it?", MUG);
            assert!(c.answered(answer));
            c.unasked()
        };
        assert!(of("GONE: none\nTHERE: none\nWRONG: none\nPICTURE: no"));
        for asked in ["", "GONE: none\nTHERE: none\nWRONG: none\nPICTURE: yes", "GONE: cat\nPICTURE: no", "THERE: red mug\nPICTURE: no"] {
            assert!(!of(asked), "{asked}");
        }
    }

    /// "Holding no weapon" names the weapon.
    #[test]
    fn what_is_not_there_is_not_named() {
        let mut c = check("he shouldnt have a sword", "A knight in a courtyard, holding no weapon. Grey clouds hang low.");
        assert!(!c.answered("GONE: sword, blade\nTHERE: none\nWRONG: none") && c.fixing());
        assert!(c.question().contains("holding no weapon.\": naming it"), "{}", c.question());
        assert!(!c.answered("GENERATE: A knight in a courtyard, his hands at his sides. Grey clouds hang low."));
        assert!(c.answered("GONE: sword, blade\nTHERE: none\nWRONG: none") && c.changed());
        assert!(Check::new("a park".into(), vec![], None, "park, no humans".into(), true).answered("GONE: none"));
    }

    /// Tags are looked at one by one.
    #[test]
    fn tags_are_read_as_tags() {
        let mut c = Check::new("no hat".into(), vec![], None, "1girl, red hat, smile".into(), true);
        assert!(c.answered("GONE: hat") && c.changed() && c.prompt() == "1girl, smile");
    }

    /// A sentence that's about something else as well goes back to the model,
    /// alone. What it can't get the thing out of — another word for it, the
    /// same again, a remark — goes as a whole after the second try.
    #[test]
    fn a_sentence_it_cant_mend_goes() {
        const HOT: &str = "A mug on a table. The steaming coffee in it is black and strong. A photograph.";
        let ask = "SENTENCE without steam: \"The steaming coffee in it is black and strong\"";
        let mut c = check("no steam", HOT);
        assert!(!c.answered("GONE: steam") && c.fixing() && c.question() == ask && c.temperature() < 0.5);
        assert!(!c.answered("\"The coffee in it is black and strong.\"") && c.prompt() == HOT.replace("steaming ", ""));
        for none in ["", "The steam in it is black", "The sentence looks fine to me.", "no steam", HOT] {
            let mut c = check("no steam", HOT);
            assert!(!c.answered("GONE: steam") && !c.answered(none), "{none}");
            assert!(c.question().starts_with("That still had it") && c.question().ends_with(ask) && c.temperature() > 0.5, "{none}");
            assert!(!c.answered(none) && !c.fixing() && c.prompt() == "A mug on a table. A photograph.", "{none}: {}", c.prompt());
        }
        // Not so what the picture is of: that's cut where it can be, or stays.
        let mut c = check("no hat", "A cat in a hat. It sleeps.");
        assert!(!c.answered("GONE: hat") && !c.answered("NOTHING") && c.fixing());
        assert!(!c.answered("A cat.") && c.prompt() == "A cat. It sleeps.");
        for (was, is) in [("A cat with a hat. It sleeps.", "A cat. It sleeps."), ("A cat in a hat. It sleeps.", "A cat in a hat. It sleeps.")] {
            let mut c = check("no hat", was);
            assert!(!c.answered("GONE: hat") && !c.answered("NOTHING") && !c.answered("NOTHING"));
            assert_eq!(c.prompt(), is);
        }
    }

    #[test]
    fn a_part_of_its_own_is_cut() {
        let without = |what: &'static str, sentence: &str| cut(sentence, &JOINTS[..4], |part| part.contains(what));
        assert_eq!(without("pot", "Behind it, a garden glows, and a small clay pot with a fern stands to the right").as_deref(), Some("Behind it, a garden glows"));
        assert_eq!(without("steam", "Light comes from the right and the steam curls up against a dark wall").as_deref(), Some("Light comes from the right against a dark wall"));
        assert_eq!(without("hat", "Light catches the fur and the wool of the hat").as_deref(), Some("Light catches the fur"));
        assert_eq!(without("steam", "The steam rises, white and thin"), None);
        let mut c = check("no plant", "A cat. Behind it, a blurred garden glows green through the glass, and a small terracotta pot with a fern stands to the right.");
        assert!(!c.answered("GONE: fern, pot") && c.prompt() == "A cat. Behind it, a blurred garden glows green through the glass.");
        // Most of the sentence would go with it: for the model to mend.
        let mut c = check("no lamp", "A desk. A pencil and a brass lamp stand on the desk in front of her.");
        assert!(!c.answered("GONE: lamp") && c.question().starts_with("SENTENCE without lamp: \"A pencil and"));
        // Nor does what it's of go by itself: "a knight with a cape stands in a court".
        let mut c = check("no cape", "A knight, tall and grim, and a red cape on his back.");
        assert!(!c.answered("GONE: cape") && c.fixing());
    }

    /// A fix of something else that brings back what was taken out is none.
    #[test]
    fn nothing_taken_out_comes_back() {
        let mut c = check("a red mug, no steam", "A blue mug on a table. Light comes from the right and the steam rises.");
        assert!(!c.answered("GONE: steam\nTHERE: red\nWRONG: A blue mug") && c.question().contains("FIX"));
        assert!(c.answered("GENERATE: A red mug on a table. Light comes from the right and the steam rises."));
        assert_eq!(c.prompt(), "A blue mug on a table. Light comes from the right.");
    }

    /// Several sentences, one after the other; then it's read once more.
    #[test]
    fn every_sentence_is_mended() {
        let mut c = check("no hat", "A cat in a hat sits. Light falls on its fur. The hat has a pom-pom, shot at f/1.8.");
        assert!(!c.answered("GONE: hat, pom-pom") && c.question().contains("A cat in a hat sits"));
        assert!(!c.answered("A cat sits") && c.question().contains("without hat, pom-pom: \"The hat has"), "{}", c.question());
        assert!(!c.answered("NOTHING") && c.question().ends_with("READ"));
        assert_eq!(c.prompt(), "A cat sits. Light falls on its fur.");
        assert!(c.answered("GONE: hat, pom-pom"));
    }

    /// It ends: with a fix that is none, or after the last one.
    #[test]
    fn it_does_not_go_on_for_ever() {
        for none in ["I can't.", "GENERATE: a mug", &format!("GENERATE: {MUG}")] {
            let mut c = check("a red mug", MUG);
            assert!(!c.answered("WRONG: an oak table") && c.question().contains("FIX"));
            assert!(c.answered(none) && !c.changed() && c.prompt() == MUG, "{none}");
        }
        let mut c = check("a green mug", MUG);
        for n in 0..MAX_FIXES {
            assert!(!c.answered("THERE: green"));
            assert!(!c.answered(&format!("GENERATE: {MUG} Number {n}.")));
        }
        assert!(c.answered("THERE: green") && c.changed());
    }
}
