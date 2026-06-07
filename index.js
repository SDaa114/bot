require('dotenv').config()
const {
  Client,
  GatewayIntentBits,
  EmbedBuilder,
  MessageFlags,
  Partials
} = require('discord.js')
const fs = require('node:fs/promises')
const path = require('node:path')
const os = require('node:os')
const crypto = require('node:crypto')
const ffmpeg = require('fluent-ffmpeg')
const ffmpegPath = require('ffmpeg-static')
const wav = require('node-wav')
const { pipeline } = require('@xenova/transformers')
const OpenAI = require('openai')

ffmpeg.setFfmpegPath(ffmpegPath)

// ─────────────────────────────────────────────
// إعدادات وتكوين قاعدة البيانات المصغرة JSON
// ─────────────────────────────────────────────
const DB_FILE = path.join(__dirname, 'message_links.json')

async function loadLinks() {
  try {
    const data = await fs.readFile(DB_FILE, 'utf8')
    return JSON.parse(data)
  } catch {
    return {}
  }
}

async function saveLinks(links) {
  await fs.writeFile(DB_FILE, JSON.stringify(links, null, 2), 'utf8')
}

// ─────────────────────────────────────────────
// DeepSeek API
// ─────────────────────────────────────────────
const DEEPSEEK_BASE_URL = 'https://api.deepseek.com/v1'
const DEEPSEEK_MODEL = process.env.DEEPSEEK_MODEL || 'deepseek-chat'

// ─────────────────────────────────────────────
// Channels
// ─────────────────────────────────────────────
const ARABIC_CHANNEL_ID = '1508343950749204583'
const ENGLISH_CHANNEL_ID = '1508343985914118175'

// ─────────────────────────────────────────────
// Flags → Languages (تحديث شامل لدعم كل الأعلام المتوقعة بدقة)
// ─────────────────────────────────────────────
const FLAG_NAME_TO_LANG = {
  '🇸🇦': 'ar', '🇪🇬': 'ar', '🇦🇪': 'ar', '🇶🇦': 'ar', '🇰🇼': 'ar', '🇧🇭': 'ar', '🇴🇲': 'ar',
  '🇯🇴': 'ar', '🇱🇧': 'ar', '🇸🇾': 'ar', '🇮🇶': 'ar', '🇾🇪': 'ar', '🇲🇦': 'ar', '🇩🇿': 'ar',
  '🇹🇳': 'ar', '🇱🇾': 'ar', '🇸🇩': 'ar', '🇵🇸': 'ar',
  '🇺🇸': 'en', '🇬🇧': 'en', '🇨🇦': 'en', '🇦🇺': 'en', '🇳🇿': 'en', '🇮🇪': 'en', '🇮🇳': 'en',
  'ye': 'ar', 'sa': 'ar', 'eg': 'ar', 'ae': 'ar', 'us': 'en', 'gb': 'en'
}

let deepseekClient = null
let transcriberPromise = null

const client = new Client({
  intents: [
    GatewayIntentBits.Guilds,
    GatewayIntentBits.GuildMessages,
    GatewayIntentBits.GuildMessageReactions,
    GatewayIntentBits.MessageContent
  ],
  partials: [
    Partials.Message,
    Partials.Channel,
    Partials.Reaction
  ]
})

function isBridgeChannel(channelId) {
  return (channelId === ARABIC_CHANNEL_ID || channelId === ENGLISH_CHANNEL_ID)
}

function getBridgeDirection(channelId) {
  if (channelId === ARABIC_CHANNEL_ID) {
    return { targetChannelId: ENGLISH_CHANNEL_ID, sourceLang: 'ar', targetLang: 'en' }
  }
  if (channelId === ENGLISH_CHANNEL_ID) {
    return { targetChannelId: ARABIC_CHANNEL_ID, sourceLang: 'en', targetLang: 'ar' }
  }
  return null
}

function getLangFromFlagEmoji(emoji) {
  if (!emoji) return null
  // فحص الاسم المباشر أو الرمز التعريفي للإيموجي
  const name = emoji.name;
  if (FLAG_NAME_TO_LANG[name]) return FLAG_NAME_TO_LANG[name];
  
  // فحص إضافي في حال كان الإيموجي مخصص أو يحمل اسماً فرعياً
  const lowerName = name.toLowerCase();
  for (const key in FLAG_NAME_TO_LANG) {
    if (lowerName.includes(key)) return FLAG_NAME_TO_LANG[key];
  }
  return null
}

function getDeepSeekClient() {
  if (!process.env.DEEPSEEK_API_KEY) {
    throw new Error('Missing DEEPSEEK_API_KEY in environment variables')
  }
  if (!deepseekClient) {
    deepseekClient = new OpenAI({
      apiKey: process.env.DEEPSEEK_API_KEY,
      baseURL: DEEPSEEK_BASE_URL
    })
  }
  return deepseekClient
}

function langLabel(code) {
  return code === 'ar' ? 'Arabic' : 'English'
}

function buildTranslationMessages(text, targetLang, sourceLang = null, history = "No history") {
  const targetLabel = langLabel(targetLang)
  const sourceHint = sourceLang
    ? `The source language is ${langLabel(sourceLang)}.`
    : 'Detect the source language automatically.'

  const systemPrompt = `
You are a professional Discord translator.
You translate messages between Arabic and English in real time.

CORE INTELLIGENCE RULES:
- Understand full chat context, not isolated messages.
- Detect tone: casual, formal, funny, sarcastic, toxic, and preserve it in the translation.
- Translate meaning, not words.
- Convert Arabic slang naturally into equivalent English slang.
- Understand Gulf/Saudi dialects and internet slang.

SLANG MAPPING:
- "يحشون" = gossip / talking behind people's backs
- "يسبون" = insult / curse / trash talk (based on severity)
- "تفلت" = mess around / joke / roast

STRICT RULES:
- Keep usernames, mentions, emojis, links, commands, code unchanged.
- Do NOT explain anything.
- Output ONLY the final translated text string in ${targetLabel}.
`.trim()

  const userPrompt = `
Chat history for context:
${history}

${sourceHint}
Target Language: Translate this message into ${targetLabel}.

Message to translate:
${text}

IMPORTANT: Use the provided context and detect the tone for the best natural translation.
`.trim()

  return [
    { role: 'system', content: systemPrompt },
    { role: 'user', content: userPrompt }
  ]
}
async function translateWithDeepSeek(text, targetLang, sourceLang = null) {
  const clientApi = getDeepSeekClient()
  try {
    const completion = await clientApi.chat.completions.create({
      model: DEEPSEEK_MODEL,
      temperature: 0.3,
      top_p: 0.9,
      frequency_penalty: 0.3,
      max_tokens: 600,
      messages: buildTranslationMessages(text, targetLang, sourceLang)
    })

    let rawResult = completion.choices?.[0]?.message?.content?.trim() || ''

    // تنظيف المخرجات في حال حاول الموديل كتابة أسطر متعددة
    const lines = rawResult.split('\n')
      .map(line => line.trim())
      .filter(line => line.length > 0)

    return lines[0] || rawResult
  } catch (error) {
    console.error('❌ DeepSeek Translation Error:', error)
    return 'Translation failed.'
  }
}

// ─────────────────────────────────────────────
// معالجة ونقل المرفقات والملفات الصوتية
// ─────────────────────────────────────────────
function isAudioAttachment(attachment) {
  const audioExtensions = new Set(['ogg', 'oga', 'mp3', 'wav', 'm4a', 'aac', 'flac', 'webm', 'opus', 'mp4'])
  const ext = attachment.name?.split('.').pop()?.toLowerCase()
  return Boolean(attachment.contentType?.startsWith('audio/') || (ext && audioExtensions.has(ext)))
}

async function getAudioBufferFromUrl(url) {
  const response = await fetch(url)
  if (!response.ok) throw new Error(`Audio download failed status: ${response.status}`)
  return Buffer.from(await response.arrayBuffer())
}

function convertAudioToWav(inputPath, outputPath) {
  return new Promise((resolve, reject) => {
    ffmpeg(inputPath)
      .noVideo()
      .audioChannels(1)
      .audioFrequency(16000)
      .format('wav')
      .on('end', resolve)
      .on('error', reject)
      .save(outputPath)
  })
}

async function getTranscriber() {
  if (!transcriberPromise) transcriberPromise = pipeline('automatic-speech-recognition', 'Xenova/whisper-tiny')
  return transcriberPromise
}

async function transcribeAudioAttachment(attachment, sourceLang = null) {
  const uid = crypto.randomUUID()
  const tempInputPath = path.join(os.tmpdir(), `voice-${uid}.input`)
  const tempWavPath = path.join(os.tmpdir(), `voice-${uid}.wav`)
  try {
    const audioBuffer = await getAudioBufferFromUrl(attachment.url)
    await fs.writeFile(tempInputPath, audioBuffer)
    await convertAudioToWav(tempInputPath, tempWavPath)

    const wavBuffer = await fs.readFile(tempWavPath)
    const decoded = wav.decode(wavBuffer)
    const monoAudio = decoded.channelData?.[0]
    if (!monoAudio) return ''

    const transcriber = await getTranscriber()
    const generateKwargs = { task: 'transcribe' }
    if (sourceLang) generateKwargs.language = sourceLang

    const result = await transcriber(monoAudio, {
      chunk_length_s: 30,
      stride_length_s: 5,
      return_timestamps: false,
      generate_kwargs: generateKwargs
    })
    return result?.text?.trim() || ''
  } catch (err) {
    console.error('❌ Transcribe error:', err)
    return ''
  } finally {
    await Promise.allSettled([fs.unlink(tempInputPath), fs.unlink(tempWavPath)])
  }
}

async function extractSourceText(message, sourceLang = null) {
  const plainText = message.content?.trim()
  if (plainText) return plainText
  const audioAttachment = message.attachments.find(attachment => isAudioAttachment(attachment))
  if (audioAttachment) return transcribeAudioAttachment(audioAttachment, sourceLang)
  return ''
}

function buildTranslationEmbed(message, translatedText, isReply = false) {
  const embed = new EmbedBuilder()
    .setColor('#5865F2')
    .setAuthor({
      name: message.author.username,
      iconURL: message.author.displayAvatarURL()
    })
    .setDescription(translatedText)
    .setTimestamp()

  if (isReply) {
    embed.setFooter({ text: '↩️ رد على رسالة مترجمة' })
  }
  return embed
}

// ─────────────────────────────────────────────
// أحداث الديسكورد: الإرسال، التعديل، والحذف
// ─────────────────────────────────────────────

client.on('messageCreate', async message => {
  try {
    if (message.author.bot) return
    const direction = getBridgeDirection(message.channel.id)
    if (!direction) return

    let sourceText = await extractSourceText(message, direction.sourceLang)
    
    const nonAudioFiles = message.attachments
      .filter(att => !isAudioAttachment(att))
      .map(att => att.url)

    if (!sourceText && nonAudioFiles.length === 0) return

    let translatedText = ''
    if (sourceText) {
      translatedText = await translateWithDeepSeek(sourceText, direction.targetLang, direction.sourceLang)
    }

    // إذا كانت الترجمة فارغة أو أعاد نفس النص الأصلي بشكل متطابق، نمنع الإرسال اللانهائي
    if (sourceText && translatedText.toLowerCase() === sourceText.toLowerCase() && direction.sourceLang === direction.targetLang) return

    const targetChannel = await client.channels.fetch(direction.targetChannelId)
    if (!targetChannel) return

    const payload = { files: nonAudioFiles }
    
    let isReply = false
    if (message.reference && message.reference.messageId) {
      const links = await loadLinks()
      const targetReplyId = links[message.reference.messageId]
      if (targetReplyId) {
        payload.reply = { messageReference: targetReplyId, failIfNotExists: false }
        isReply = true
      }
    }

    if (translatedText) {
      payload.embeds = [buildTranslationEmbed(message, translatedText, isReply)]
    }

    const sentMessage = await targetChannel.send(payload)

    const links = await loadLinks()
    links[message.id] = sentMessage.id
    links[sentMessage.id] = message.id 
    await saveLinks(links)

  } catch (error) {
    console.error('❌ Bridge translation error:', error)
  }
})

client.on('messageUpdate', async (oldMessage, newMessage) => {
  try {
    if (newMessage.author?.bot) return
    if (!isBridgeChannel(newMessage.channel.id)) return

    const links = await loadLinks()
    const targetMessageId = links[newMessage.id]
    if (!targetMessageId) return 

    const direction = getBridgeDirection(newMessage.channel.id)
    if (!direction) return

    const sourceText = await extractSourceText(newMessage, direction.sourceLang)
    const nonAudioFiles = newMessage.attachments.filter(att => !isAudioAttachment(att)).map(att => att.url)

    let translatedText = ''
    if (sourceText) {
      translatedText = await translateWithDeepSeek(sourceText, direction.targetLang, direction.sourceLang)
    }

    const targetChannel = await client.channels.fetch(direction.targetChannelId)
    if (!targetChannel) return

    const targetMessage = await targetChannel.messages.fetch(targetMessageId).catch(() => null)
    if (!targetMessage) return

    const payload = { files: nonAudioFiles, embeds: [] }
    if (translatedText) {
      const isReply = !!newMessage.reference
      payload.embeds.push(buildTranslationEmbed(newMessage, translatedText, isReply))
    }

    await targetMessage.edit(payload)

  } catch (error) {
    console.error('❌ Error during message update sync:', error)
  }
})

client.on('messageDelete', async message => {
  try {
    if (!isBridgeChannel(message.channel.id)) return

    const links = await loadLinks()
    const targetMessageId = links[message.id]
    if (!targetMessageId) return

    const direction = getBridgeDirection(message.channel.id)
    if (!direction) return

    const targetChannel = await client.channels.fetch(direction.targetChannelId)
    if (!targetChannel) return

    const targetMessage = await targetChannel.messages.fetch(targetMessageId).catch(() => null)
    if (targetMessage) {
      await targetMessage.delete()
    }

    delete links[message.id]
    delete links[targetMessageId]
    await saveLinks(links)

  } catch (error) {
    console.error('❌ Error during message delete sync:', error)
  }
})

// ─────────────────────────────────────────────
// Flag Translation (الترجمة عبر التفاعل بالإيموجي)
// ─────────────────────────────────────────────
client.on('messageReactionAdd', async (reaction, user) => {
  try {
    if (user.bot) return
    if (reaction.partial) await reaction.fetch().catch(() => null)
    const message = reaction.message
    if (message.partial) await message.fetch().catch(() => null)
    
    if (!message.guild || message.author?.bot) return
    if (isBridgeChannel(message.channel.id)) return 

    const targetLang = getLangFromFlagEmoji(reaction.emoji)
    if (!targetLang) return

    const sourceText = await extractSourceText(message)
    if (!sourceText) return

    const translatedText = await translateWithDeepSeek(sourceText, targetLang)
    if (!translatedText) return

    const embed = buildTranslationEmbed(message, translatedText)
    await message.reply({ embeds: [embed] })
  } catch (error) {
    console.error('❌ Flag reaction translation error:', error)
  }
})

// ─────────────────────────────────────────────
// التشغيل والاتصال بالخدمات
// ─────────────────────────────────────────────
client.once('ready', () => {
  console.log(`✅ Logged in as ${client.user.tag}`)
  console.log(`🌐 Connected Directly to DeepSeek API`)
  console.log(`🤖 Active Model: ${DEEPSEEK_MODEL}`)
})

client.login(process.env.DISCORD_TOKEN)