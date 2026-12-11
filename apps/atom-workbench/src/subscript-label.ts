// ν_ref with "ref" lowered, in words a shared control writes as plain text (a Field's label, a table's header):
// Unicode has no subscript f, so such a node is kept typeset -- the words up to "_ref" and the lowered "ref" are drawn
// by CSS (`content: attr(data-text)`), the words after it stay text. What its owner wrote stays its measure (a
// Field's label column, a table's column widths are measured from the words given, never from the node), and the
// node's own text is only what follows "ref" -- the unit of a header, which the shared checks read as the heading's
// words. Words its owner writes again (a refresh, which no longer finds its words there) are typeset again in the same
// task, before anything is drawn; its aria-label says the whole words.
const MARK='_ref';

function drawn(className:string,text:string):HTMLElement{const span=document.createElement('span');span.className=className;span.dataset.text=text;return span;}

/** What `node` says, its drawn words included ("ν − ν_ref / MHz"). */
function words(node:Node):string{
  if(node instanceof HTMLElement&&node.dataset.text!==undefined)return node.classList.contains('subscript')?`_${node.dataset.text}`:node.dataset.text;
  return node.nodeType===Node.TEXT_NODE?(node as Text).data:[...node.childNodes].map(words).join('');
}

function typeset(node:HTMLElement):void{
  const walker=document.createTreeWalker(node,NodeFilter.SHOW_TEXT),found:Text[]=[];
  for(let text=walker.nextNode() as Text|null;text;text=walker.nextNode() as Text|null)if(text.data.includes(MARK))found.push(text);
  for(const text of found){
    const parts=text.data.split(MARK),pieces:Node[]=[];
    parts.forEach((part,k)=>{
      const last=k===parts.length-1;
      if(part)pieces.push(last?document.createTextNode(part):drawn('typeset-text',part));
      if(!last)pieces.push(drawn('subscript','ref'));
    });
    // One piece of its parent's layout (a flex cell spaces its children apart).
    const typesetWords=document.createElement('span');typesetWords.className='typeset';typesetWords.append(...pieces);
    text.replaceWith(typesetWords);
  }
  // Its name for assistive technology, which does not read the drawn words.
  if(found.length)node.setAttribute('aria-label',words(node));
}

/** `node` typeset now and whenever its words are written again. */
export function keepSubscripts(node:HTMLElement):void{
  typeset(node);
  new MutationObserver(()=>typeset(node)).observe(node,{childList:true,characterData:true,subtree:true});
}
